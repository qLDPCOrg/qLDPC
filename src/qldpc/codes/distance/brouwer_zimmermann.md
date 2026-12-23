# Brouwer-Zimmermann distance search in qLDPC

<a name="sec-scope"></a>
## Purpose and scope

The Brouwer-Zimmermann algorithm can find a minimum distance without weighing every nonzero word.
This guide explains when qLDPC can skip words or stop a search, proves the bounds that justify those decisions, and shows how qLDPC identifies and counts the words it weighs.
[brouwer_zimmermann_code.md](brouwer_zimmermann_code.md) explains how the code runs these searches, including the coset searches of `CosetLeaderSearch`, and lists the correctness requirements that a change must preserve.

<a name="sec-algorithm"></a>
## The Brouwer-Zimmermann algorithm

This section describes the Brouwer-Zimmermann (BZ) algorithm for classical codes ([arXiv:1603.06757](https://arxiv.org/abs/1603.06757v2)) and its adaptation to quantum codes ([arXiv:2408.10743](https://arxiv.org/abs/2408.10743v2)).

<a name="sec-problem"></a>
### The distance problem

BZ works over the binary field, where addition is bitwise XOR.
`wt(v)` denotes the Hamming weight of a binary word `v`, meaning its number of nonzero coordinates.

For a classical code with generator matrix `G`, the distance is the smallest weight of a nonzero codeword:

$$
d = \min_{v \in V,\;v \ne 0} \mathrm{wt}(v),
\qquad V = \mathrm{rowspan}(G).
$$

For a quantum code, the distance is the smallest weight of a nontrivial logical operator.
Let `S` be the span of the stabilizers (or, for a subsystem code, the stabilizers and gauge operators), and let `V` be the span of `S` together with the logical operators.
Words in `S` act trivially on the encoded information, so the nontrivial logical operators are the words in `V` that are outside `S`.
If the code encodes at least one logical qubit (`V ≠ S`), its distance is

$$
d = \min_{v \in V \setminus S} \mathrm{wt}(v).
$$

Both definitions are instances of one problem: given binary spaces `S ⊆ V` with `V ≠ S`, find the lightest word in `V \ S`, where a classical code has `S = {0}`.
A word in `V \ S`, a nonzero codeword or a nontrivial logical operator, is called **eligible**.

<a name="sec-bounds-and-certificates"></a>
### Upper bounds and lower certificates

BZ groups words by how many basis rows it takes to form them.
A **basis** `G` of `V` is a matrix of `r = dim(V)` independent rows that span `V`.
Its `N` columns correspond to the **coordinates** of a word.
We ignore coordinates that are zero on every word of `V`.
Each word of `V` is `aG` for exactly one **coefficient vector** `a`, a binary vector of length `r` that selects rows.
The number of selected rows, `wt(a)`, is the word's **coefficient weight**.
A **layer** is the set of words of one coefficient weight.

BZ keeps track of two quantities:

- A **witness** is an eligible word whose weight is known; the lightest witness has weight `U`, an **upper bound** on the distance.
- A **lower certificate** is a proven bound `L` on the weight of every eligible word not yet examined.

BZ examines words layer by layer, from coefficient weight one.
Each layer can only lower `U`, and it raises `L`, since each word that remains unexamined is a sum of more rows.
Once `L ≥ U`, no unexamined word is lighter than the best witness, so `U` is the distance.
Information sets explain why the unexamined words must be heavy.

<a name="sec-information-sets"></a>
### Systematic bases and information sets

An **information set** is a set `I` of `r` coordinate indices (column indices) such that the columns of the basis indexed by `I` form a rank-`r` matrix.
Row reduction on `I` produces a **systematic basis** `G_I`, whose restriction to `I` is the identity matrix:

$$
G_I[:,I] = I_r.
$$

The columns indexed by `I` are the **pivot columns** of `G_I`.

Write `v|_I` for the restriction of a word `v` to `I`.
If `v = aG_I`, then

$$
v|_I = a\,G_I[:,I] = a\,I_r = a,
$$

so `wt(v) ≥ wt(v|_I) = wt(a)`: the coefficient weight of a word in `G_I` bounds its weight.
**Searching a basis through weight `t`** means examining every XOR of at most `t` of its rows; each XOR that a search examines is a **candidate**.
After searching `G_I` through weight `t`, every unexamined word `v` therefore has `wt(v) ≥ wt(v|_I) ≥ t+1`.

<a name="sec-search-bases"></a>
### Search bases and rank-deficient blocks

BZ searches a **disjoint family** of `m` **search bases** `G_1, ..., G_m` of `V`, each row reduced on its own **block** `B_i` of columns, with the blocks pairwise disjoint.
The blocks are chosen greedily: `B_1` is an information set, `B_2` an information set among the other columns, and so on, and any columns that contain no further information set form one last block, of rank less than `r`.

If `B_i` has rank `r_i`, row reducing on `B_i` gives a basis `G_i` of `V` whose first `r_i` rows, the **pivot rows**, have distinct pivot columns in `B_i`, and whose other rows are zero on `B_i`.
A word `v` of coefficient weight at least `t+1` in `G_i` selects at least `t + 1 - (r - r_i)` pivot rows, each of which contributes a distinct one to `v|_{B_i}`, so

$$
\mathrm{wt}(v|_{B_i}) \ge b_i(t) := \max(0,\;t+1-(r-r_i)),
$$

which is `t + 1` for an information set, as in [Systematic bases and information sets](#sec-information-sets).
The bound counts only the ones on the `r_i` pivot columns of the block, so it also holds for the block that contains only those columns.
qLDPC records only these pivot columns as the block of a rank-deficient search basis, and uses them to compute coverage and to delete pivot columns.

<a name="sec-stopping-certificate"></a>
### The stopping certificate

Suppose that every search basis of [Search bases and rank-deficient blocks](#sec-search-bases) has been searched through weight `t`.
An eligible word `v` that none of them examined has `wt(v|_{B_i}) ≥ b_i(t)` for every `i`, and since the blocks are disjoint,

$$
\mathrm{wt}(v) \ge \sum_i b_i(t) =: L(t),
$$

which is `m(t+1)` if every block is an information set.
`L(t)` is the lower certificate.
It bounds only unexamined words, so it can exceed the distance.
Once `L(t) ≥ U`, the search can stop.

BZ is therefore the following loop:

1. Build the search bases `G_1, ..., G_m` from disjoint blocks, as in [Search bases and rank-deficient blocks](#sec-search-bases).
2. Examine layer one, the rows of the search bases, and let `U` be the weight of the lightest eligible row.
3. For `t = 1, 2, ...`, compute `L(t)`, and stop if `L(t) ≥ U`.
   Otherwise examine every selection of `t + 1` rows in each search basis, lowering `U` whenever a lighter eligible word is found.

The search terminates with the exact distance, at the latest after layer `r`, when every nonzero word has been examined.
Algorithm 1 of [arXiv:1603.06757](https://arxiv.org/abs/1603.06757v2) gives this loop and this certificate for disjoint and rank-deficient blocks.

The certificate can also advance within a layer.
If the first `j` search bases have been searched through weight `t`, and the others through `t-1`, an unexamined eligible word has

$$
\mathrm{wt}(v) \ge \sum_{i \le j} b_i(t) + \sum_{i > j} b_i(t-1) =: L(t, j).
$$

`L(t, 0) = L(t-1)` and `L(t, m) = L(t)`.
Equation (5) of Lisoněk and Trummer gives `L(t, j)` ([References](#sec-references)).
Completing layer `t` in search basis `j` is step `(t, j)`, and the steps run in the order `(1, 1), ..., (1, m), (2, 1), ...`.
When layer `t` starts, qLDPC finds the least `j` with `L(t, j) ≥ U`, or `m` if there is none, and searches only the first `j` bases in that layer.
It searches these bases one at a time, and stops early once a word lowers `U` to at most the bound of a completed step.
Stopping within a layer can save most of the last layer, which often dominates the cost of a search.

<a name="sec-excluding-stabilizers"></a>
### Excluding stabilizers

For a quantum code, the lightest word in `V` may lie in `S`, and such a word must not lower `U`.
Section 2.1 of [arXiv:2408.10743](https://arxiv.org/abs/2408.10743v2) therefore checks whether a candidate lighter than `U` lies in `S`, which qLDPC tests with quotient labels ([Quotient labels for the stabilizer test](#sec-quotient-labels)).
The certificate of [The stopping certificate](#sec-stopping-certificate) is unchanged, since it holds for all unexamined words.

<a name="sec-pauli-weight"></a>
### Pauli weight as Hamming weight

An X-type or Z-type Pauli operator on `n` qubits is a binary vector of length `n`, whose Hamming weight is its physical weight.
A general Pauli operator is a row `[x | z]` of length `2n`, whose physical weight `wt_P` counts the qubits on which `x` or `z` is nonzero.
Section 2.4 of [arXiv:2408.10743](https://arxiv.org/abs/2408.10743v2), following White and Grassl ([References](#sec-references)), maps it to

$$
T(x,z) = (x \mid z \mid x+z),
$$

which has Hamming weight two on each qubit with a nontrivial Pauli operator and zero on the others, so

$$
\mathrm{wt}_{H}(T(v)) = 2\mathrm{wt}_{P}(v).
$$

`T` is linear and injective, so BZ searches `T(S) ⊆ T(V)` on `3n` coordinates, and the distance is half the Hamming weight that it finds.

<a name="sec-extensions"></a>
## Extensions and optimizations

The following sections describe how qLDPC extends [The Brouwer-Zimmermann algorithm](#sec-algorithm), and credit published work on their techniques.

- Bounds: [Overlapping search bases](#sec-overlapping-bases) and [Rounding the certificate to a proven weight multiple](#sec-weight-multiples) raise the certificate, and [Sharing witnesses between CSS sectors](#sec-shared-witnesses) lowers the upper bound `U`.
- Speed: [Quotient labels for the stabilizer test](#sec-quotient-labels), [Packed enumeration with pivot-column deletion](#sec-packed-enumeration), [Skipping completions by completion tables](#sec-completion-tables), and [Minimum weights of cosets](#sec-coset-min-weights) save work.
  None changes a distance, a count, or the minimum weight of a coset.
  With completion tables, though, a coset query can return a heavier word and a weaker lower bound than without them ([Tables in coset searches](#sec-completion-cosets), in the section on completion tables).
- Both: [Images of an information set under automorphisms](#sec-automorphisms) let a search use the images of one information set in its certificate while scanning only that set, which raises the certificate and saves work.

[Families for coset searches](#sec-coset-families) extends the certificates of families of search bases to the coset searches of `CosetLeaderSearch`, and the sections on rounding, packed enumeration, and completion tables each say how coset searches use their technique.

[Example: disjoint and overlapping families](#sec-worked-example) compares a disjoint and an overlapping family on one code.

[Counting logical operators](#sec-counting) adapts the search to count logical operators.

<a name="sec-overlapping-bases"></a>
### Overlapping search bases

An information set has `r` columns, so a disjoint family has at most `floor(N / r)` of them, and the other columns form at most one rank-deficient block, which can add little or nothing to `L(t) = Σ_i b_i(t)` (as in [Example: disjoint and overlapping families](#sec-worked-example)).
An **overlapping family of search bases** lets blocks share columns, so it can hold more information sets, but a column in several blocks then counts in several terms `b_i(t)`.
[Heuristics and cost models](brouwer_zimmermann_code.md#sec-heuristics) says when searches build overlapping families, and how large.

<a name="sec-overlapping-certificate"></a>
#### The certificate of an overlapping family

Let the **maximum coverage** `C` of a family be the largest number of its blocks that contain one column.
If every search basis of the family has been searched through weight `t`, an unexamined eligible word `v` has `wt(v|_{B_i}) ≥ b_i(t)` for every `i`, and each of its ones lies in at most `C` blocks, so

$$
\sum_i b_i(t) \le \sum_i \mathrm{wt}(v|_{B_i}) \le C\mathrm{wt}(v),
\qquad\text{hence}\qquad
L(t) = \left\lceil \frac{\sum_i b_i(t)}{C} \right\rceil.
$$

For `m` information sets, `L(t) = ceil(m(t+1)/C)`, which beats a disjoint family of `k` information sets when `m/C > k`.
`C = 1` recovers [The stopping certificate](#sec-stopping-certificate), and within a layer the same argument divides the sum that defines `L(t, j)` by `C`.
For example, the code generated by `101` and `011` has distance two, and a disjoint family holds one information set.
Its three pairs of columns are information sets with `C = 2`, so after layer one `L(1) = ceil(3·2/2) = 3`; this bound on unexamined words exceeds the distance, and the search stops with `U = 2`.

Proposition 5 of Lisoněk and Trummer gives this certificate for information sets ([References](#sec-references)).
Zimmermann's extension of Brouwer's algorithm also searches overlapping information sets, but with a different certificate, which Algorithm 2.5 of Grassl's chapter gives ([References](#sec-references)).

<a name="sec-coset-families"></a>
#### Families for coset searches

The coset searches of `CosetLeaderSearch` ([Coset searches](brouwer_zimmermann_code.md#sec-coset-searches) in `brouwer_zimmermann_code.md`) search a coset `u + V` to answer **queries**: whether the coset has a word of weight at most a given maximum weight.
For each search basis `G_i`, fix an **offset**, a word of the coset that is zero on the pivot columns of `B_i`.
Every word of the coset is the offset plus a unique sum of rows of `G_i`, so once `G_i` has completed layer `t`, an unexamined word has at least `b_i(t)` ones on `B_i`, as a word of `V` does.
So every certificate above holds for cosets, and any family of search bases of `V` works for every coset of `V`.
The `MinimumDistance` function of the GAP package GUAVA, given a linear code and a word, searches the coset of the word with offsets in the same way, over disjoint information sets ([References](#sec-references)).

<a name="sec-weight-multiples"></a>
### Rounding the certificate to a proven weight multiple

If every eligible weight is a multiple of an integer `D`, an unexamined eligible word weighs at least `D * ceil(L(t)/D)`, so the certificate can be rounded up to that value.
Grassl's chapter notes this rounding ([References](#sec-references)).
In qLDPC, the distance functions pass `D = 2` for general Pauli problems, whose map `T` of [Pauli weight as Hamming weight](#sec-pauli-weight) doubles every weight, and qLDPC infers `D = 2` when every row of the basis of `V` has even weight, since sums of even words are even.
qLDPC infers only parity.
Since `wt(u + v) = wt(u) + wt(v) - 2|u ∩ v|`, every word of `V` has a weight divisible by four exactly when every row does and every two rows overlap evenly: the rows `11110` and `01111` weigh four, but their sum `10001` weighs two.
That stronger test mainly helps doubly even classical codes, since a CSS sector passes it only if every logical operator of the sector lies, as a binary vector, in the span of the stabilizers of the other type.

By the same identity, a divisor of the weights of `V` need not divide those of a coset `u + V`: every word of `V = {0000, 1111}` has a weight divisible by four, but `1000 + V` has the weights one and three.
Parity does carry over: if `V` is even, every word of `u + V` has the parity of `wt(u)`.
So a coset search of an even code rounds each bound up to the coset's parity, which it reads from the word of the coset's syndrome ([Coset searches](brouwer_zimmermann_code.md#sec-coset-searches) in `brouwer_zimmermann_code.md`).
It does no other rounding:

- A search of the X or Z parts of errors, which searches the cosets of a classical code, rounds when that code is even.
- A search of Pauli errors by their CSS weight `max(|x|, |z|)` rounds when the words `[x | z]` of its code are even.
  It first rounds its bound on the Hamming weight of `[x | z]` up to the coset's parity, and then bounds the CSS weight by half that bound, rounded up.
  Until it has visited every word, each step of [The stopping certificate](#sec-stopping-certificate) raises its Hamming bound by at most one.
  So, with or without parity rounding, the first step whose halved bound exceeds the query's maximum weight has a halved bound of exactly that maximum weight plus one, unless it is the step that visits every word.
  Rounding can still stop a query of an odd coset sooner: when its Hamming bound reaches twice the maximum weight, rather than when it exceeds it.
- A search of Pauli errors by their physical weight does not round, since every word `T(x, z)` is even, and rounding a bound up to an even integer does not change half of it, rounded up.

<a name="sec-shared-witnesses"></a>
### Sharing witnesses between CSS sectors

The distance of a CSS code is `min(d_x, d_z)`, the lesser of the distances of its X and Z sectors.
qLDPC runs one BZ search for each sector, or only for the X sector if a qubit permutation maps each sector onto the other ([problems.md](problems.md#sec-one-sector)).
It advances the searches in round-robin order, one layer at a time, and lets a witness of either sector, which is a nontrivial logical operator, lower the `U` of both.
Each search keeps its own certificate, search bases, coverage, and weight divisor, since its certificate bounds only the unexamined words of its sector.
For example, if the X sector finds a witness of weight seven and the Z sector has only even words, the Z search stops once its own certificate reaches `U = 7`, having shown only `d_z ≥ 8`.
A joint search therefore determines `min(d_x, d_z)`, but not always both sector distances.

<a name="sec-quotient-labels"></a>
### Quotient labels for the stabilizer test

The test of [Excluding stabilizers](#sec-excluding-stabilizers) decides whether a candidate lies in `S`; quotient labels decide this without reducing the candidate against a basis of `S`.
Let `s = dim(S)` and `q = dim(V/S)`, and take an **adapted basis** `G` of `V`, whose first `s` rows span `S` and whose other `q` rows span `V` modulo `S`.
Give its rows the **labels** `M`, an `r × q` matrix whose first `s` rows are zero and whose last `q` rows form the identity:

```text
G = [ s rows spanning S          ]      M = [ zero, s x q     ]
    [ q rows spanning V modulo S ]          [ identity, q x q ]
```

Then `aG ∈ S` exactly when `aM = 0`, so a candidate is eligible exactly when the XOR of the labels of its selected rows is nonzero; a classical search, with `S = {0}`, needs no labels.
Every row operation `G' = EG` that builds a search basis must also give `M' = EM`, or the test would accept stabilizers or reject logical operators.

<a name="sec-packed-enumeration"></a>
### Packed enumeration with pivot-column deletion

A search basis is stored with `N_stored` columns, which include all-zero columns, unlike the `N` coordinates of [Upper bounds and lower certificates](#sec-bounds-and-certificates).
A search packs the rows of the basis into 64-bit machine words, so that an XOR costs one operation per machine word and a weight is a population count.
It enumerates the **supports** of a layer, its sets of selected row indices, in lexicographic order.
Consecutive supports share their first rows, whose XOR a search computes once, so extending a support costs one XOR of a row, as in the saved additions of [arXiv:1603.06757](https://arxiv.org/abs/1603.06757v2).

In `G_i`, each pivot row has a one in its own pivot column of `B_i`, and the other rows are zero on `B_i`, so the word of a support of `w` rows has a **pivot one** for each selected row with index below `r_i` (counting from 0), so `w` pivot ones for an information set.
The support alone determines that count, so qLDPC deletes the pivot columns before packing, and weighs a word as its pivot ones plus the population count of its **tail**, its restriction to the remaining columns.
For example, with `r = 2` and rows `1 0 | 1 1` and `0 1 | 1 0`, the support `{0, 1}` has the tail `0 1` and the weight `2 + 1 = 3` of the full word `1 1 0 1`.
Deletion shrinks a stored row from `ceil(N_stored/64)` to `ceil((N_stored - r_i)/64)` machine words, but saves less time than that, since label XORs, comparisons with `U`, and loop overhead do not shrink.

Coset searches by Hamming weight ([Coset searches](brouwer_zimmermann_code.md#sec-coset-searches)) also weigh words by their tails, in the queries that they predict will examine many words ([Heuristics and cost models](brouwer_zimmermann_code.md#sec-heuristics)).
The offset of a search basis is zero on its pivot columns ([Families for coset searches](#sec-coset-families)), so the count of pivot ones still holds, and the tail keeps every remaining column, even one on which no row has a one, since an offset can have ones there.

<a name="sec-automorphisms"></a>
### Images of an information set under automorphisms

Many codes come with a group of qubit or bit permutations that preserve them, such as the translations of both halves of a multivariate bicycle code, or the cyclic shifts of a cyclic code.
Such a group lets a search use many information sets in its certificate while scanning only one, which removes most of the cost of the layers that dominate a search.

<a name="sec-automorphism-certificate"></a>
#### The certificate of an automorphism family

An **automorphism** of a problem is a permutation `g` of the coordinates that maps `V` and `S` onto themselves.
It therefore maps eligible words to eligible words of the same weight, and an information set `I` to an information set `g(I)`.
qLDPC supplies only permutation automorphisms of a code, which permute bits or qubits and apply no single-qubit gates.
For a Pauli problem, it applies the same permutation of the qubits to each of the three parts `x`, `z`, and `x+z` of `T` in [Pauli weight as Hamming weight](#sec-pauli-weight).
A wrong generator would make the certificate unsound, so a search first checks that each generator maps `V` and `S` onto themselves, and raises an error if one does not.
For a Pauli problem, `T` commutes with the lifted permutation, so verifying the lifted permutation verifies the original one.
For a group `Γ` of automorphisms, the images `g(I)` for `g ∈ Γ` form an **automorphism family**.

Suppose that a search has examined or skipped every word `v` with `wt(v|_I) ≤ t`, as searching `G_I` through weight `t` does.
If an eligible word `c` has at most `t` ones on some `g(I)`, then `g⁻¹(c)`, of the same weight, has at most `t` ones on `I`.
So the search has either examined `g⁻¹(c)`, in which case it weighs at least `U`, or skipped it, which completion tables do only for words that weigh at least `U` ([Skipping completions by completion tables](#sec-completion-tables)).
So an eligible word lighter than `U` has at least `t+1` ones on every image, and the certificate of the family bounds its weight.
Once that certificate reaches `U`, the search therefore stops with the exact distance.
It scans only `I`, so the certificate of every image advances once per layer at the cost of scanning one search basis.

A column in an orbit `O` of `Γ` lies in `|I ∩ O| |Γ| / |O|` images, so `C = |Γ| max_O |I ∩ O| / |O|`, and the certificate of [Overlapping search bases](#sec-overlapping-bases), before the rounding of [Rounding the certificate to a proven weight multiple](#sec-weight-multiples), is

$$
L(t) = \left\lceil (t+1) \min_O \frac{|O|}{|I \cap O|} \right\rceil
$$

over the orbits that meet `I`.
It is strongest when every orbit `O` has the same **share** `|I ∩ O| / |O|`, which is then `r/N`: for example, when there is a single orbit, or when the orbits are the two halves of a multivariate bicycle code and `I` has `r/2` columns in each.
Then `L(t) = ceil(N(t+1)/r)`, which no coverage-divided certificate of a family of information sets beats, since `m` sets of maximum coverage `C` have `m r ≤ C N`.

Section 3.3 of White's thesis bounds the weight of unexamined words in another way, from the cycles of an automorphism ([References](#sec-references)).

<a name="sec-scanned-set"></a>
#### Choosing the scanned set

The certificate holds for any information set `I`, but by the formula above it grows as the **largest share** `max_O |I ∩ O| / |O|` of `I` falls.
So qLDPC row reduces on the nonzero columns, and then exchanges pivots between orbits to lower the largest share.
For two orbits, the exchanges reach the least largest share of any information set; with more orbits, they are a heuristic.
[_information_sets/automorphism_families.py](_information_sets/automorphism_families.py) gives the rule of the exchanges, and why it is optimal for two orbits.

<a name="sec-automorphism-gate"></a>
#### When a search uses an automorphism family

Finding automorphisms, verifying them, and building their family can cost more than a whole easy search.
Before a light witness turns up, the work estimate ([Work estimates](brouwer_zimmermann_code.md#sec-work-estimates) in `brouwer_zimmermann_code.md`) cannot tell whether a search is easy.
So a distance search:

- starts with the families of [Search bases and rank-deficient blocks](#sec-search-bases) and [Overlapping search bases](#sec-overlapping-bases);
- asks for automorphisms at most once for each sector:
  - before matroid partitioning, if the search would partition: a switch would discard the partitioned family, so the search skips partitioning if the automorphism family would do no more work than any partitioned family could;
  - otherwise, before its first costly layer;
- weighs the rows of `G_I`, layer one of the automorphism family, which may lower `U`, and switches to that family only if its estimated work is less than the work that the current family has left; after a switch, it scans `G_I` from layer two.

A switch keeps the answer exact.
The search has weighed the rows of `G_I`, the words with a single one on `I`, so the certificate `L(1)` of the automorphism family holds, and scanning from layer two raises it.
An eligible word lighter than `U` is unexamined by both families, so both of their bounds hold for it, and the search keeps the larger.
The witnesses that the first family found still count in `U`.
[_brouwer_zimmermann/distance.py](_brouwer_zimmermann/distance.py) gives the steps of this decision, which, on several threads, meets the requirement "Decide only from what a layer leaves the same on any number of threads" of [Correctness requirements](brouwer_zimmermann_code.md#sec-requirements).

<a name="sec-automorphism-sources"></a>
#### Where automorphisms come from

The distance functions use the automorphisms that their caller gives.
Unless it measures the distance from a vector, the method `get_distance_exact` of a binary code gives them the permutation automorphisms that the code knows:

- those that its construction provides, such as the cyclic shifts of a cyclic code;
- with the optional `pybliss` package, those that Junttila and Kaski's tool bliss ([References](#sec-references)) finds in the Tanner graphs of the code's checks.

The docstrings of `get_known_permutation_automorphism_group` in [codes/common.py](../common.py) list these automorphisms.

<a name="sec-worked-example"></a>
### Example: disjoint and overlapping families

Take the X sector of the 64-qubit `MBCode` of a test in [_brouwer_zimmermann/distance_test.py](_brouwer_zimmermann/distance_test.py).
It has 64 coordinates and dimension `r = 41`.
Its lightest eligible row has weight eight, so initially `U = 8`, and all its words are even, so `D = 2`.

A disjoint family holds `floor(64/41) = 1` information set, and the rank-deficient block of the other columns adds nothing to `L(t)` for `t ≤ 17`, so pruning drops it ([Heuristics and cost models](brouwer_zimmermann_code.md#sec-heuristics)).
Then `L(t) = t + 1`, and the search stops after layer six, when `L(6) = 7` rounds up to eight.
An overlapping family of `m = 3` information sets with `C = 2`, for example, reaches `L(4) = ceil(3·5/2) = 8` after layer four, even before rounding.
Within a layer ([The stopping certificate](#sec-stopping-certificate)), qLDPC stops sooner: after the first search basis of layer four, the bound `ceil((5+4+4)/2) = 7` rounds up to eight.

| Family | Last layer | Candidates in layers two and above |
| --- | ---: | ---: |
| Disjoint, one search basis | 6 | $\sum_{w=2}^{6}\binom{41}{w} = 5{,}358{,}536$ |
| Overlapping, three search bases, `C = 2` | 4 | $3\sum_{w=2}^{3}\binom{41}{w} + \binom{41}{4} = 135{,}710$ |

The counts leave out layer one, whose rows give the initial `U`, and the cost of building and packing the search bases.

<a name="sec-completion-tables"></a>
### Skipping completions by completion tables

The layers that a search scans last dominate its cost, and most of their words weigh far more than `U`.
For example, the X sector of the [[288, 12, 18]] code of [arXiv:2308.07915](https://arxiv.org/abs/2308.07915v2) has dimension `r = 150`.
So in each of its search bases, the layer of eight rows has `binom(150, 8)` supports, about `5 × 10^12`.
qLDPC skips whole groups of supports when a lower bound read from **completion tables** proves that none of their words is lighter than `U`.
A distance search or count can build tables only for a search basis whose block is an information set, such as the one set of an automorphism family, and builds them where it predicts that they pay off (see [When a search uses the tables](#sec-completion-gate) below).
Coset searches by Hamming weight use them too, in the queries that they predict will examine many words ([Heuristics and cost models](brouwer_zimmermann_code.md#sec-heuristics)), even in search bases whose blocks are not information sets.

<a name="sec-completion-bound"></a>
#### Bounds on completions

Write a search basis whose block is an information set as `G = [I_r | P]`, with the pivot columns first, so that the word of a support of `w` rows weighs `w` plus the weight of its tail, the sum of its rows of `P` ([Packed enumeration with pivot-column deletion](#sec-packed-enumeration)).
Fix a **prefix**, the first `w - 2` rows of a support, whose rows of `P` sum to `p`, and a row `s`.
The supports with that prefix whose next row is at least `s` are completed by the pairs `s ≤ i < j < r`, and weigh `w + wt(p + P_i + P_j)`.
For disjoint blocks `J_b` of the tail columns, every pair satisfies

$$
\mathrm{wt}(p + P_i + P_j) \ge B = \sum_b m_b,
\qquad
m_b = \min_{s \le i < j < r} \mathrm{wt}\big((p + P_i + P_j)|_{J_b}\big),
$$

so if `w + B ≥ U`, the search skips all these completions.
`B` ignores eligibility, and lets different blocks take their minima at different pairs, which only weakens it.
It stays sound only if it minimizes over every pair, its blocks are disjoint, and it takes the rows in the search's order, which decides the pairs from row `s` on.
The number of pivot ones must be exactly `w`, which holds only for an information set ([Search bases and rank-deficient blocks](#sec-search-bases)), or be bounded as in [Tables in coset searches](#sec-completion-cosets) below.

<a name="sec-completion-lookups"></a>
#### Tables and lookups

For each block and each `s`, a table stores the Hamming distance from every value of `p` on the block to the nearest sum of a pair from row `s` on.
The table for `s` starts from that for `s + 1`: the new pairs of row `s` lower the distance at their sums to zero, and a breadth-first search from those sums lowers the distances around them.
The breadth-first search does not expand a value whose distance it does not lower, since the distances beyond that value are already at most its distance plus their number of steps from it.
With blocks of `β` columns, the tables take `(r - 1) Σ_b 2^|J_b|` bytes, and building them costs about `2^β β^2` steps for each block, plus a step for each pair of rows on each block, plus the cost of writing each table.
A lookup reads one entry per block.
Such tables are what Felner, Korf, and Hanan, writing on heuristic search in artificial intelligence, call additive pattern databases: their entries for disjoint parts of a problem add up to a lower bound ([References](#sec-references)).
The scan looks up the bound each time it tries a new first row `s` for the pair that completes a prefix, and if `w + B ≥ U`, skips every completion of the prefix from row `s` on.
Until it skips, the scan looks up the bounds of one prefix for consecutive values of `s`.
So, for each value on a block, the tables store the entries for all `s` next to each other, and these lookups share cache lines.
A bound for a larger `s` is stronger, so a support is skipped exactly if the bound of its own `s` reaches `U - w`.
The threads of a split layer ([Behavior that spans modules](brouwer_zimmermann_code.md#sec-cross-file-behavior)), and coset queries that run concurrently, each read shared tables, so a table must be complete before any scan reads it, and unchanged while scans do ([Correctness requirements](brouwer_zimmermann_code.md#sec-requirements)).

<a name="sec-completion-contracts"></a>
#### Certificates and contracts

A skipped word weighs at least the value of `U` when it was skipped, and hence any later `U`, so an eligible word lighter than `U` has been neither skipped nor examined, and the arguments of [The stopping certificate](#sec-stopping-certificate) hold for it.
The certificate `L` bounds only such words, and can exceed the weights of skipped words, as it can those of words examined through their images ([Images of an information set under automorphisms](#sec-automorphisms)), so the distance is at least `min(L, U)`, not `L`.
Since no skipped word is lighter than `U` at any later time, a scan with tables on one thread finds the same witnesses in the same order as one without, an early exit ([Behavior that spans modules](brouwer_zimmermann_code.md#sec-cross-file-behavior)) returns the same weight, and the search stops when it would without skipping.
On several threads, the witnesses and their order can differ, and so can the result of an early exit, which still lies between the distance and the cutoff.
The value of `U` after each layer, and hence where the search stops, is the same as on one thread ([Behavior that spans modules](brouwer_zimmermann_code.md#sec-cross-file-behavior)).
These arguments hold for each search basis with its own tables.
So when a search scans the bases of a layer one at a time, it can skip in each of them, and stop after any basis whose step `(t, j)` certifies `U` by the certificate of its family.

Words that weigh exactly `U` can be skipped, since they cannot lower `U`.
But a search whose answer depends on the words up to a given weight must never skip a word of that weight, so it replaces `U` with the least bound that proves a word heavier than that weight.
A count of the words of weight `t` ([Correctness requirements](brouwer_zimmermann_code.md#sec-requirements)) skips only completions that all weigh more than `t`, as if its best weight were `t + 1`.
So none of its skipped words needs counting, and the certificate of its last step, which exceeds `t`, rules out any word of weight `t` that it neither visits nor skips.
A coset query of maximum weight `ω` skips at the limit `h(ω)` of [Tables in coset searches](#sec-completion-cosets) below, and a search for the minimum weight of a coset skips at the incumbent of [Minimum weights of cosets](#sec-coset-min-weights).

<a name="sec-completion-cosets"></a>
#### Tables in coset searches

In a coset search by Hamming weight, the queries that the search predicts will examine many words ([Heuristics and cost models](brouwer_zimmermann_code.md#sec-heuristics)) skip completions by tables in layers of two or more rows.
The scan seeds every prefix with the tail `o` of the offset ([Families for coset searches](#sec-coset-families)), so the tables bound `wt(o + p + P_i + P_j)`.
The tables cover the tail columns up to the last on which a row has a one.
The bound ignores ones of `o` beyond that column, which only weakens it.
The block of the search basis need not be an information set.
If the block has rank `r_i`, the first `r_i` rows of the search basis are its pivot rows ([Search bases and rank-deficient blocks](#sec-search-bases)).
The word of a support has one pivot one for each pivot row in the support, and none for the other rows of the support ([Packed enumeration with pivot-column deletion](#sec-packed-enumeration)).
So a completion has one pivot one for each pivot row of its prefix.
The pair of rows that completes the prefix adds at least `max(0, 2 - (r - r_i))` more, since only `r - r_i` rows are not pivot rows.
The bound adds the sum of these two counts to `B` in place of `w`; for an information set, that sum is `w`.

A query of maximum weight `ω` skips the completions whose bound reaches `h(ω)`, the least bound that proves a word of the coset heavier than `ω`.
The **weight factor** `η` of [Coset searches](brouwer_zimmermann_code.md#sec-coset-searches) in `brouwer_zimmermann_code.md` is two in a search of Pauli errors and one in a search of X or Z parts.
Then `h(ω)` is `η ω + 1`, or `η ω` if the search rounds to the parity of the coset and `η ω` has the other parity.
No skipped word lies within `ω`, and the query visits the other words in the order of a scan without tables, so it finds the same first word within `ω`, if there is one.
Otherwise, it returns the lightest word that it weighed, possibly heavier than without tables.
If it skipped any word, it also returns the lower bound `R`: `h(ω)`, rounded up to the coset's parity where the search rounds, then divided by `η` and rounded up ([Rounding the certificate to a proven weight multiple](#sec-weight-multiples)).
Every word that the query skipped, weighed, or did not visit lies beyond `ω`, so it weighs at least `R`, the least weight beyond `ω` that a word of the coset can have.
A query that skipped nothing returns the bound of a scan without tables, which is never below `R`.

Until a query finds a word within `ω`, its lightest word has a Hamming weight of at least `h(ω)`, so skipping at `h(ω)` skips at least as much as skipping at the weight of that word, as a distance search does.
It therefore weighs no more words, at the price of the heavier word and smaller bound above.

<a name="sec-completion-gate"></a>
#### When a search uses the tables

Tables cost memory, a build, and lookups, and save only the supports that they skip.
The share of supports that they skip depends on the code, the scanned search basis, and the order of its rows.
Tables save at most a constant factor of a layer, since the scan still looks up a bound for each prefix, and the number of prefixes grows like the number of supports for fixed `w/r`.
So, just before it scans a search basis in a large layer, a distance search or count predicts from a sample of supports whether tables would make the layer cheaper, and uses them only then.
The choice changes only work, since every skip rests on a computed bound ([Certificates and contracts](#sec-completion-contracts)).
[_information_sets/completion_bounds.py](_information_sets/completion_bounds.py) gives the steps of the choice and its cost model; on several threads, the choice meets the requirement "Decide only from what a layer leaves the same on any number of threads" of [Correctness requirements](brouwer_zimmermann_code.md#sec-requirements).

<a name="sec-coset-min-weights"></a>
### Minimum weights of cosets

For each coset, the [BZ batch search for minimum weights](_brouwer_zimmermann/coset.py) finds the minimum weight up to a limit `ω` in one search.
It returns that weight if it is at most `ω`, and `ω + 1` otherwise.
The last paragraph of this section describes the exception for a component search with a floor.
Queries at successively larger limits would repeat the work of earlier queries.

Starting with the [word of the syndrome](brouwer_zimmermann_code.md#sec-coset-searches), the search keeps `U`, the smaller of `ω + 1` and the weight of the lightest word found so far.
The search stops when the bound at the end of a step reaches `U`, or when `U` falls to or below the previous step's bound during a step.
In either case, every unvisited word weighs at least `U`, so `U` is the minimum if `U ≤ ω`.

On `n` qubits no coset has minimum weight above `n`.
The search therefore uses the family and completion tables for a query at `min(ω, n)`.
The query's planned stopping step is late enough to cover every layer the search scans.
As `U` falls, the search's own stopping step can move earlier.
The search skips bases that add nothing to the bound at its current stopping step, since they add nothing to any earlier bound either.
GUAVA's `MinimumDistance` also finds the minimum weight of a coset in one search ([References](#sec-references)).

With `h(ω)` and the weight factor `η` of [Tables in coset searches](#sec-completion-cosets), the scans of a search by Hamming weight keep only the words lighter than an **incumbent**: `h(ω)` until the search finds a word within `ω`, and then `η U`, the Hamming weight of the lightest word.
In a search of Pauli errors by physical weight, whose words `T(x, z)` are all even, and of X or Z parts of an even code, every word of the coset has the parity of `η U`, so scans then lower the incumbent to `η U - 1`, keeping the same words and letting tables skip more.
Completion tables skip the completions whose bound reaches the incumbent, or, once a scan finds a lighter word, the Hamming weight of that word.
So the search skips no word lighter than its answer, and in a coset without a word within `ω`, it weighs and skips exactly the words of a query at `ω`.
A search of Pauli errors by CSS weight weighs words by that weight, and keeps those lighter than `U`.

For the CSS weight on a CSS state, `CosetLeaderSearch` first searches the X part.
If its weight `w_x` is at most `ω`, it then searches the Z part with the floor `w_x`, and any word within `w_x` ends that search ([problems.md](problems.md#sec-coset-leader-search)).

<a name="sec-counting"></a>
### Counting logical operators

`CSSLogicalCounter` of [logical_counts.py](logical_counts.py) counts the nontrivial logical operators of a given weight `t` in a binary CSS code, where `t` is by default the distance `d`.
Its BZ method scans each sector in layers of a family of search bases, but stops and skips only as [Skipping completions by completion tables](#sec-completion-tables) and [Correctness requirements](brouwer_zimmermann_code.md#sec-requirements) allow, so that it visits every eligible word of weight `t`.
A word lies in the layer of its coefficient weight in each search basis, so one step visits it first, and only that step counts it, as on page 6 of Bouyuklieva and Bouyukliev ([References](#sec-references)).
A count uses no automorphisms, since it counts each word individually and does not track orbit sizes.
The X and Z sectors of a self-dual code, whose X and Z checks span the same space, are equal.
So a counter scans only one of them if it knows the code to be self-dual: if it was built from such checks, or deformed from such a counter by a gate that acts alike on X and Z.

<a name="sec-pauli-counts"></a>
#### Full Pauli counts

A nontrivial logical Pauli operator `(x, z)` of weight `d` and support `Q` takes one of two disjoint forms, since `x`, which commutes with the Z stabilizers, is a nontrivial X logical or an X gauge operator:

- `x` is a nontrivial X logical, which weighs at least `d` and so has support `Q`, and `z` is one of the `2^(d - rank(S_X[:, Q]))` words supported in `Q` that commute with the X stabilizers `S_X`.
- `x` is an X gauge operator, so `z` is a nontrivial Z logical, which has support `Q` for the same reason, and `x` is one of the `2^(rank(G_X) - rank(G_X[:, ~Q]))` words supported in `Q` in the span of the X gauge generators `G_X`.

So the scans of the X and Z sectors return histograms of these exponents over their words of weight `d`.
In a self-dual code, no nonzero gauge operator lies within the support `Q` of a nontrivial X logical `x` of weight `d`, since adding the gauge operator to `x` would give a lighter nontrivial logical.
So a nonzero word within `Q` that commutes with `S_X` is not a gauge operator but a nontrivial logical of weight at most `d`, which must be `x` itself.
Hence in the first form `z` is `0` or `x`, and in the second `x` is `0`: `Q` carries exactly three operators, of types X, Y, and Z, and the full count is three times the X count.
Above `d`, an operator need not have the support of a nontrivial X or Z logical, so a full count raises an error if its scans find a nontrivial X or Z logical lighter than `t`.

<a name="sec-deformed-counters"></a>
#### Deformed counters

A local CSS-preserving Clifford gate maps the X part of an operator on its target qubits by an invertible binary matrix `matrix_x`, and the Z part by `(matrix_x^-1)^T`, which preserves commutation.
So the gate maps the gauge operators, stabilizers, and sectors of a code onto those of the deformed code, and a basis of a sector, row by row, to a basis of the new sector with the same quotient labels ([Quotient labels for the stabilizer test](#sec-quotient-labels)).
For each basis family that a counter keeps, the deformed counter reduces each mapped search basis again on the pivot columns of its block, with its labels.
If every search basis keeps its rank there, the family keeps its blocks, ranks, and coverage; otherwise the counter builds the family again.
A gate can change the parity of words, so the counter infers the weight divisor of [Rounding the certificate to a proven weight multiple](#sec-weight-multiples) again.
It can also change the distance, so the counter searches for the distance again.

<a name="sec-references"></a>
## References

- [arXiv:1603.06757v2](https://arxiv.org/abs/1603.06757v2): Algorithm 1 gives the classical algorithm with disjoint and rank-deficient blocks.
- [arXiv:2408.10743v2](https://arxiv.org/abs/2408.10743v2): Sections 2.1 and 2.4 adapt it to quantum codes.
- M. Grassl, "Searching for linear codes with large minimum distance," in *Discovering Mathematics with Magma*, Springer, 2006, pp. 287-313 ([doi:10.1007/978-3-540-37634-7_13](https://doi.org/10.1007/978-3-540-37634-7_13)): Algorithm 2.5 gives Zimmermann's certificate for overlapping information sets, and page 299 rounds the certificate to a weight divisor.
- P. Lisoněk and L. Trummer, "Algorithms for the minimum weight of linear codes," *Advances in Mathematics of Communications* 10(1), 195-207, 2016 ([doi:10.3934/amc.2016.10.195](https://doi.org/10.3934/amc.2016.10.195)): equation (5) gives the certificate within a layer, Proposition 5 the coverage-divided certificate, and Section 5.1 builds families of information sets with bounded coverage by matroid partitioning.
- G. White and M. Grassl, "A new minimum weight algorithm for additive codes," in *2006 IEEE International Symposium on Information Theory*, IEEE, 2006, pp. 1119-1123 ([doi:10.1109/ISIT.2006.261958](https://doi.org/10.1109/ISIT.2006.261958)): the method, which Section 2.4 of arXiv:2408.10743 follows, of computing the minimum weight of an additive code as half the minimum Hamming weight of a binary code.
- [gap-packages/guava](https://github.com/gap-packages/guava/blob/e3bce700b7dfd100b17241ebfd95b9cfe0757060/lib/codeops.gi#L568-L686), `lib/codeops.gi`, lines 568-686 at commit `e3bce70`: `MinimumDistance(C, w)` finds the minimum weight of the coset `w + C` of a linear code `C` by searching disjoint information sets, each with an offset of the coset that is zero on that set.
- G. White, *Enumeration-Based Algorithms in Linear Coding Theory*, PhD thesis, University of Sydney, 2006 ([hdl:2123/8084](https://hdl.handle.net/2123/8084)): Section 3.3 and Theorem 3.10 (pages 81-84) bound the weight of unexamined words of a code with known automorphisms by a sum over disjoint sets of columns: one term for each chosen cycle of an automorphism longer than `r`, from the images of a window of the cycle within an information set, rounded up on its own, and the usual terms on the other sets.
- T. Junttila and P. Kaski, "Engineering an efficient canonical labeling tool for large and sparse graphs," in *Proceedings of the Ninth Workshop on Algorithm Engineering and Experiments (ALENEX)*, SIAM, 2007, pp. 135-149 ([doi:10.1137/1.9781611972870.13](https://doi.org/10.1137/1.9781611972870.13)), and "Conflict propagation and component recursion for canonical labeling," in *Theory and Practice of Algorithms in (Computer) Systems (TAPAS)*, Springer, 2011, pp. 151-162 ([doi:10.1007/978-3-642-19754-3_16](https://doi.org/10.1007/978-3-642-19754-3_16)): the bliss tool, which `pybliss` wraps.
- A. Felner, R. E. Korf, and S. Hanan, "Additive pattern database heuristics," *Journal of Artificial Intelligence Research* 22, 279-318, 2004 ([doi:10.1613/jair.1480](https://doi.org/10.1613/jair.1480)): additive pattern databases.
- S. Bouyuklieva and I. Bouyukliev, "An extension of the Brouwer-Zimmermann algorithm for calculating the minimum weight of a linear code," *Mathematics* 9(19), 2354, 2021 ([doi:10.3390/math9192354](https://doi.org/10.3390/math9192354)): page 6 lists the codewords of a given weight without repetition.
