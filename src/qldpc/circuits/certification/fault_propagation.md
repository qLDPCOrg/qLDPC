# Exact certification of bounded fault propagation in qLDPC

<a name="sec-scope"></a>
## Purpose and scope

This guide proves that qLDPC's certifier decides exactly whether a state-preparation circuit has bounded fault propagation.
It also proves that the certifier, when asked for more than one counterexample, reports one minimal violation of each set of equivalent ones, by increasing fault weight.
It explains how the certifier searches, and states what a change to its listing on threads must keep.
It is for contributors who change the certifier.
It does not discuss why bounded fault propagation matters for fault tolerance.

<a name="sec-definitions"></a>
## Definitions

<a name="sec-faults"></a>
### Faults, primitive faults, and acceptance

An **error mechanism** is one error instruction of the detector error model (DEM) that the certifier returns: that of the circuit with any flag detectors, and with one noiseless detector for each stabilizer of the prepared state.
A **fault** `F` is a set of error mechanisms, written as a vector in `GF(2)^N`, and its **fault weight** `|F|` is their number.
A **primitive fault** `j` is a single error mechanism, and a fault **contains** its primitive faults and the faults made of them.
Let `P` be the binary matrix whose entry `(d, j)` is 1 if primitive fault `j` flips detector `d`, for each detector that the certifier post-selects on.
The **flags** of `F` are `P F`, and `F` is **accepted** if `P F = 0`, so the accepted faults are the codewords of the code with parity checks `P`.

<a name="sec-syndromes"></a>
### Syndromes and Pauli weight

Let `g_1, ..., g_n` generate the stabilizer group of the prepared state on `n` output qubits.
Entry `i` of the **syndrome** of a Pauli error is 1 if the error anticommutes with `g_i`, and two errors are **equivalent**, leaving the same state, exactly when their syndromes agree.
Column `j` of the **fault syndrome matrix** `S` is the syndrome `s_j` of the error that primitive fault `j` leaves on the output qubits, so a fault `F` leaves an error of syndrome `S F`.
The **Pauli weight** of an error is its **physical weight**, the number of qubits that it acts on, or its **CSS weight** `max(|x|, |z|)`, for its X and Z supports `x` and `z`.
Let `μ(s)` be the smallest Pauli weight of an error with syndrome `s`, so that the **residual weight** of `F` is `μ(S F)`.
`F` **violates** the bound if `μ(S F) > |F|`, and fault propagation is **bounded** up to fault weight `K`, a positive integer or ∞, if no nonzero accepted fault of fault weight at most `K` violates it (Definition 3 in Section 4.2 of [arXiv:0904.2557](https://arxiv.org/abs/0904.2557)).

<a name="sec-facts"></a>
## Facts that the certifier relies on

<a name="sec-subadditive-weight"></a>
### Pauli weight is subadditive

Pauli weight is subadditive, for CSS weight because `max(a + c, b + d) ≤ max(a, b) + max(c, d)`, so `μ(S F) ≤ Σ μ(s_j)` over the primitive faults `j` of `F`.

<a name="sec-heavy-primitive-fault"></a>
### A violating fault contains a heavy primitive fault

Call a primitive fault **heavy** if `μ(s_j) ≥ 2`, and **light** otherwise.
By [subadditivity](#sec-subadditive-weight), a fault of light primitive faults satisfies the bound, so every violating fault contains a heavy primitive fault.

<a name="sec-irreducible-faults"></a>
### Irreducible accepted faults suffice

An **irreducible accepted fault** is a nonzero accepted fault that contains no other (a minimal codeword).
A violating accepted fault `F` of the smallest fault weight is irreducible: if it contained a nonzero accepted fault `G`, then `G` and `F + G` would be lighter accepted faults that satisfy the bound, and [subadditivity](#sec-subadditive-weight) would give `μ(S F) ≤ |G| + |F + G| = |F|`.
So it is enough to check irreducible accepted faults.
More generally, every violating accepted fault `F` contains a violating irreducible one.
If `F` contains a nonzero accepted fault `G ≠ F`, then `G` and `F + G` are lighter accepted faults contained in `F`.
One of them violates the bound, since otherwise subadditivity would again give `μ(S F) ≤ |F|`.
Repeating this ends at an irreducible one.
So the **minimal violations**, the violating accepted faults that contain no other violating accepted fault, are exactly the violating irreducible accepted faults.

<a name="sec-fault-weight-bound"></a>
### Irreducible accepted faults have fault weight at most `rank(P) + 1`

The accepted faults that `F` contains are the null vectors of the columns `P[:, F]` of its primitive faults, so `F` is an irreducible accepted fault exactly when the all-ones vector spans that null space, and rank-nullity then gives `|F| = rank(P[:, F]) + 1 ≤ rank(P) + 1`.
So no fault above `min(K, rank(P) + 1)` needs checking.

<a name="sec-dropped-signatures"></a>
### Duplicate and zero signatures can be dropped

The **signature** of a primitive fault is the pair of its flags and its syndrome, and the flags and syndrome of a fault depend only on the signatures of its primitive faults.
Dropping a primitive fault of zero signature, or two of equal signatures, from a violating accepted fault leaves a lighter one.
So the search keeps one primitive fault for each distinct nonzero signature, the **kept primitive faults**, whose flags still have rank `rank(P)`.

<a name="sec-css-state"></a>
### A state is CSS exactly when `rank(W_X) + rank(W_Z) = n`

To choose the default Pauli weight, the certifier tests whether the prepared state is **CSS**, generated by stabilizers without Z parts and stabilizers without X parts.
With `W_X` and `W_Z` the X and Z parts of `g_1, ..., g_n`, these two kinds of stabilizers span `n - rank(W_Z)` and `n - rank(W_X)` dimensions and meet only in the identity, so the state is CSS exactly when `rank(W_X) + rank(W_Z) = n`.

<a name="sec-search"></a>
## The search

<a name="sec-syndrome-radius"></a>
### An upper bound on all residual weights

Let `U` consist of zero and any known light syndromes, and let `n` be the number of output qubits.
Every Pauli weighs at most `n`.
If every syndrome has a representative of weight at most `r`, a violation must have fault weight at most `r - 1`.
The search can therefore use the smaller of this limit and the [rank bound](#sec-fault-weight-bound) when trying to certify many faults at once.
The same limit applies to the listing even if that attempt fails.

To improve the bound, optionally work modulo a nonzero `v` for which `U + v = U`.
Keep the smaller packed integer of each pair `u, u + v`.
This clears the highest bit of `v` and is a linear projection with kernel spanned by `v`.
Every nonempty sum of projected labels from `U` lifts to either syndrome at the same cost: add `v` to one summand if needed.
The empty sum lifts at cost at most one, since `v` itself belongs to `U`.

Choose a basis from the projected labels, or directly from `U` without a projection.
If its size `d` is less than the dimension required to span all syndromes (`n - 1` with the projection, `n` without it), keep the bound `n`.
Otherwise every syndrome in this space is a sum of at most `d` basis labels.
Suppose one more known light label is the sum of `m` basis labels.
Instead of using `j` of those labels, one may use that extra label and the remaining `m - j`.
The cheaper expression uses at most `floor((m + 1) / 2)` labels from this relation.
Counting also the `d - m` other basis labels gives the bound `max(1, d - floor(m / 2))`, including the cost of lifting the empty sum.
Use the longest such relation found by reducing the labels in order, with `m = 0` if none is found.

<a name="sec-flag-blocks"></a>
### Certifying many faults by blocks of flags

After checking the unflagged primitive faults separately, the search can sometimes rule out every remaining irreducible violation at once.
When the rank and user limits permit weight three, write `k` for the largest fault weight left to check after the [residual bound](#sec-syndrome-radius).
If `k < 2`, only the singletons needed checking.
Otherwise try splitting the flags into `B ≥ k` consecutive blocks of equal width, ignoring unused high bits.
For example, a preparation can measure the same checks in `B` rounds.
The argument does not require this circuit structure.

Take a binary linear map `L` from one block to output syndromes.
For each flagged primitive fault with syndrome `s` and blocks `p₁, …, p_B`, consider the list

```
s, s + L p₁, …, s + L p_B.
```

Mark each position whose entry is not known to have residual weight at most one.
Suppose each primitive fault marks at most `floor(B / k)` positions, counting equal entries in different positions separately.
For any accepted fault of at most `k` such primitives, at most `k floor(B / k) ≤ B` of the `B + 1` positions have a mark in any of its lists.
In a remaining position the sum of the entries is the output syndrome: each block sums to zero by acceptance, and `L` is linear.
By subadditivity the residual weight is at most the fault weight.
Thus the search can omit the entire listing, whether it seeks one violation or all of them.

When `B < 2k`, a heavy primitive already has its one allowed mark in the first position, so none of its blocks may be zero.
The search tries only block counts up to the fewest flags flipped by any heavy primitive fault, even for `B ≥ 2k` where this heuristic can miss a proof.
To choose `L`, take a basis of block values from primitive faults with identical blocks, in order, assigning each basis value the syndrome of the fault that supplied it.
These faults then have zero translated syndrome in every block.
The search reduces block values and syndromes together by binary elimination, and checks the lists of **all** flagged primitives, counting only zero and syndromes already known to be light as safe.
If no split succeeds, the search can try other maps.

<a name="sec-layers"></a>
### Changing the map without splitting the flags

The same argument works with any `k + 1` linear maps from all flags to syndromes.
For each primitive fault with signature `(p, s)`, the entry for map `L` is `s + L p`.
Call the faults whose entries are not known light the exceptions of that map.
Every accepted violation made of flagged primitives must contain an exception of each map.
Indeed, the flags sum to zero by acceptance, so the translated entries sum to the original syndrome, which cannot be a sum of one light entry per primitive.
So `k + 1` disjoint sets of exceptions suffice, and a single empty set suffices at any weight.

Start with the zero map.
Keep a basis of flag vectors with assigned images, using a different pivot bit for each vector and clearing each pivot from every other vector.
Give the nonpivot coordinate vectors image zero, so that the image of any flag is the sum of the assigned images at its pivot bits.
To construct the next map, extend the assignment to include all the current exceptions.
For each exception `(p, s)`, try to assign image `s` to `p`, reducing the flags and syndrome together.
An independent flag adds a basis vector, preferably with a pivot bit that occurs in few flags.
For a dependent flag the image is already fixed, and the attempt fails unless the reduced syndrome is known light.
These steps preserve the assignment on the old span, though the map can change elsewhere.
Thus each completed extension makes the previous exceptions light permanently.
After `k` extensions, the resulting map's exceptions are disjoint from all `k` earlier sets, without having to compute this last set.

The search limits the work and storage used to find these proofs.
If no proof succeeds, the search falls back to listing up to the reduced limit.

<a name="sec-checking-one-fault"></a>
### Checking one fault

The search decides exactly whether `μ(S F) ≤ |F|`, and whether a primitive fault is heavy, with the minimum-weight oracle `qldpc.codes.distance.CosetLeaderSearch`.
The method and tuning of the oracle can change the error that it returns and its lower bound, but never whether it finds an error of weight at most the threshold (see the docstring of `qldpc.codes.distance.MinWeightBound`), and only that decides the verdict and the faults that the certifier reports as counterexamples.

Two tests let the search for a first violation skip the oracle for a listed fault `F`.

1. It keeps a Pauli error with syndrome `s_j`, a **representative**, for each primitive fault `j`, and `F` satisfies the bound if the product of the representatives of its primitive faults has Pauli weight at most `|F|`.
2. When the search looks for the first violation, it also remembers the syndrome of each fault that it lists, in a table that grows within the memory limit.
   If a fault `G` listed earlier has the syndrome `S F`, then `|G| ≤ |F|`, since faults come by increasing fault weight, so either `G` violated the bound and the search stopped there, or `μ(S F) = μ(S G) ≤ |G| ≤ |F|`.
   A full table takes no more syndromes, so the search may check some syndromes more than once.

<a name="sec-listing-once"></a>
### Listing each irreducible accepted fault once

In this section, faults contain only [kept primitive faults](#sec-dropped-signatures).
A primitive fault with zero flags is an irreducible accepted fault by itself, and no larger one contains it.
A **flag class**, or class, is the set of kept primitive faults with the same nonzero flags, its **members**.
Two members of one class form an irreducible accepted fault of fault weight two, so a larger irreducible accepted fault has at most one member of each class.
Call classes **independent** if their flags are linearly independent, and call `m ≥ 3` distinct classes a **class codeword** if their flags sum to zero and every proper nonempty subset of them is independent.
Choosing one member of each class of a class codeword gives each irreducible accepted fault of fault weight `m ≥ 3` exactly once.

Since only a fault that [contains a heavy primitive fault](#sec-heavy-primitive-fault) can violate the bound, the search orders the kept primitive faults with nonzero flags heavy first, lists the members of each class in this order, and orders the classes by their first members.
So the classes that contain a heavy primitive fault, the **start classes**, come first, and their heavy members, which the code calls the **start members**, come first in them.
The search lists only the class codewords that start with a start class, chooses one member of each of their classes in turn, and skips the rest of a class as soon as every member chosen so far is light and every member that it could still choose, in this class or a later one, is light.
For fault weight two, it chooses two members of a start class in order, the first of them heavy.
Without [pair exclusions](#sec-pairs), this lists each irreducible accepted fault that contains a heavy primitive fault once, and nothing else.
The class codewords come from the [walk by shared flags](#sec-shared-flags).

<a name="sec-shared-flags"></a>
### Listing class codewords by shared flags

Order the classes as the search does, with the start classes first, and write a class codeword as `c_1 < ... < c_m` in this order.
Its classes `c_1, ..., c_{m-1}` are independent, and the flags of `c_m` are their sum.
The **walk by shared flags** adds to the classes chosen so far only a class that shares a flag bit with the sum of their flags, as the depth-first search of [connected_cluster.md](../../codes/distance/connected_cluster.md#sec-depth-first-search) does for the codewords of a sparse code, with the classes as variables and the flag bits as checks.

For a set `A` of classes, let `σ(A)` be the sum of their flags, and `f(c)` the flags of a class `c`.
Each class holds all the kept primitive faults with its nonzero flags, so the flags of the classes are nonzero and pairwise distinct.
So a single class is independent, and at most one class has given flags.
A class `z` **closes** a set `B` of classes if `z` is not in `B` and `f(z) = σ(B)`; `z` need not come after the classes of `B`.
The **root** of a class codeword is its first class, and the walk lists the class codewords of fault weight `m ≥ 3` whose root is a given start class `r`.
It visits **states**, each an independent set `A` of classes that contains `r`, with a set `Φ(A)` of **forbidden** classes.
The following description and proof concern the walk without [pair exclusions](#sec-pairs).
It starts at `A = {r}` with no class forbidden, and adds classes only to states with `|A| ≤ m - 3`, so every state has at most `m - 2` classes.
A class is **available** at a state if it comes after `r` and is neither in `A` nor in `Φ(A)`.
At each state, the walk chooses a bit `b` of `σ(A)`, which is nonzero since `A` is independent.
The **candidates** of the state are the available classes whose flags have bit `b`, in their order, and the walk tries each of them, `x`, in turn.

- If `|A| ≤ m - 3` and `A ∪ {x}` is independent, the walk visits the state `A ∪ {x}`, a **child** of `A`, with `Φ(A ∪ {x})` the union of `Φ(A)` and the candidates of `A` before `x`.
  A state is **below** the states from which the walk reaches it through children.
  So forbidden classes stay forbidden below a state, and once the walk has tried a candidate of `A`, it is forbidden in the later children of `A` and below them.
- If `|A| = m - 2` and `A ∪ {x}` is independent, the walk **finds** the class codeword `A ∪ {x, z}` if an available class `z` closes `A ∪ {x}`, that is, has flags `σ(A) + f(x)`.
  The classes have distinct flags, so at most one class can.

The bit `b` can be any bit of `σ(A)`, and the arguments below hold for any choice.

**The walk finds only class codewords with root `r`.**
When it finds `A ∪ {x, z}`, the `m - 1` classes of `A ∪ {x}` are independent, and `z`, which is neither in `A` nor `x`, has the sum of their flags.
By rank-nullity, the only nonempty subset of these `m` classes whose flags sum to zero is the whole set, so they form a class codeword, and every class but `r` was available, so comes after `r`.

**The walk finds every class codeword with root `r`.**
Let `C` be one, and call a state **on the way to** `C` if `A` is contained in `C` and no class of `C \ A` is forbidden; the first state, `{r}`, is one.
At such a state, every class of `C \ A` is available, and since `σ(C \ A) = σ(A)`, some class of `C \ A` has bit `b`; let `x` be the first such candidate.
The candidates before `x` are not in `C \ A`, so if `|A| ≤ m - 3`, the child `A ∪ {x}`, a proper subset of `C` and so independent, is on the way to `C` too, and if `|A| = m - 2`, the walk finds `C` with the available class `z` such that `C \ A = {x, z}`.
By induction on `|A|`, the walk finds `C`.

**The walk finds each class codeword once.**
States at or below two children `A ∪ {u}` and `A ∪ {u'}` of a state, with `u` before `u'`, differ, since `u` is forbidden at and below `A ∪ {u'}`; so the walk visits each state once.
Suppose that it finds `C` at states `A` and `A'`, with candidates `x` and `x'` and closing classes `z` and `z'`.
If `A = A'`, exactly one of the two classes of `C \ A` has bit `b`, since `σ(A)` does, and both `x` and `x'` have it, so the two findings are one.
Otherwise, let `B ∪ {u}` and `B ∪ {u'}`, with `u` before `u'`, be the children of the state where the paths to `A` and `A'` diverge, swapping `A` and `A'` if needed.
Then `u` is in `A`, and so in `C`, but forbidden at `A'`, so it is neither in `A'` nor `x'` nor `z'`, which are available: a contradiction.

**Order.**
The walk lists a root in one or more **passes**, each a walk of the states from the root.
A pass **keeps** the class codewords that it finds in an array of `D ≥ 2` rows, and when it ends, sorts them in lexicographic order and **releases** them to be expanded into faults.
The roots come in order, and each is the first class of its class codewords, so the search releases all its class codewords in lexicographic order.
The result depends on the listing only through this sequence (see [threads](#sec-listing-on-threads)).

**Roots with many class codewords.**
Before it examines a class that could complete a class codeword, the walk makes room: if the array is full, it **halves** it, keeping the first `⌊D/2⌋` sorted rows, and from then on keeps only the class codewords before the first one dropped, its **ceiling**.
A later pass over a root keeps only the class codewords after its **floor**, the last one released before.
The floor and the ceiling never change which states a pass visits, so the pass still finds each class codeword once, and since a halving drops exactly the rows at or after its new ceiling, the array always holds exactly the class codewords found so far between the floor and the current ceiling.
So each pass releases the next class codewords of the root in order, at least `⌊D/2⌋` of them if it halved, and the root is done after a pass that did not halve.

**The probes.**
The walk finds `z` by looking up a linear hash of `σ(A) + f(x)` in the **map of classes by hash**, and compares flags in full, since different flags can share a hash.

<a name="sec-skipping-listed-syndromes"></a>
### Skipping faults whose syndromes are listed

The search skips some faults that the table of syndromes would leave out ([Checking one fault](#sec-checking-one-fault), case 2) without looking them up.
Take two choices `U` and `U'` of members of the first `ℓ < m` classes of a class codeword, where the search chooses `U` first, and either both or neither contain a heavy primitive fault.
The rule that skips the rest of a class depends only on the member, the later classes, and whether a heavy member came before, so the search completes both by the same choices `R`.
If `S U = S U'`, each fault `U' + R` has the syndrome of the earlier fault `U + R`, so the search skips them when it has remembered the syndrome of `U`, as it does for a limited number of choices of each class codeword.

The search skips only while the table has had room for every syndrome.
The table then holds, by induction on the listing order, the syndrome of every earlier fault, whether looked up or skipped, so skipping changes neither the faults that the search checks nor the table.
Exactness needs less: the first fault with a given syndrome is never skipped, and the first violation is such a fault.

<a name="sec-sparse-flags"></a>
### Taking differences of flags

In the search for one smallest violation, the first heavy primitive sometimes repeats a short block of flags.
For block width `b`, replace every flag vector `p` by `p XOR (p << b)`, truncating to the original number of bits.
This linear map is triangular with unit diagonal.
It preserves equalities, dependencies, and the order of the classes, hence also the sorted class codewords.
The [walk](#sec-shared-flags) can take a different path to them.
Use this change only when it at least halves the number of incidences between classes and flag bits.

<a name="sec-pairs"></a>
### Forbidding replaceable pairs

When taking differences, the search for one smallest violation also rules out some pairs of distinct classes.
For flags `p` and `q`, require that **every** choice of one member each can be replaced by one primitive with flags `p XOR q` so that the change in syndrome has residual weight at most one.
The replacement can depend on both members.
It suffices to recognize zero and the syndromes of known light primitives.
To find such triples of classes, take one set bit of `p`: exactly one of the other two classes has this bit.
Limiting probes, member choices, and exclusions may leave replaceable pairs undiscovered.

If an accepted violation contains such a pair, remove it and toggle its replacement.
The result is accepted and lighter by one or three, depending on whether the replacement was absent or present.
By [subadditivity](#sec-subadditive-weight), its residual weight drops by at most one, so it still violates the bound.
No smallest violation contains the pair.
This does not hold for inclusion-minimal violations, since the replacement may be new.

Only the search for one smallest violation, in increasing order of fault weight, uses this rule.
Each chosen class, including the root, forbids its recorded partners until it is removed.
The walk marks only newly forbidden classes, so backtracking preserves earlier marks.
For a codeword without a recorded pair, these additional marks on its path never forbid a class in the codeword.
The [completeness argument](#sec-shared-flags) still applies: at every state on its path the first remaining candidate in that codeword is available.
Skipping a marked sibling does not change the path, since that sibling remains forbidden throughout the subtree.
Every omitted codeword contains a replaceable pair, though not every such codeword need be omitted.
For example, the last candidate and its closer need not be checked against one another.
Sorting each pass preserves the order of surviving codewords.

<a name="sec-first-violation"></a>
### The first violation has the smallest fault weight

The search checks the kept primitive faults with zero flags.
The [residual bound](#sec-syndrome-radius), [flag blocks](#sec-flag-blocks), or [successive maps](#sec-layers) may prove that no flagged irreducible violation remains.
Otherwise the search checks the [listed faults](#sec-listing-once) of fault weight 2, 3, and so on, up to `min(K, rank(P) + 1)` or the lower limit given by the residual bound, and reports the first violation, which is accepted.
A violating accepted fault of the smallest fault weight is [irreducible](#sec-irreducible-faults), stays such a fault when each primitive fault is replaced by the [kept primitive fault](#sec-dropped-signatures) of its signature, and is a primitive fault with zero flags or [contains a heavy one](#sec-heavy-primitive-fault), with [fault weight at most `rank(P) + 1`](#sec-fault-weight-bound).
It survives the [pair exclusions](#sec-pairs), so the search checks it, and no violation of a smaller fault weight exists for it to report first.
If the search finds no violation, no violating accepted fault of fault weight at most `K` exists, so fault propagation is bounded up to fault weight `K`.

<a name="sec-all-violations"></a>
### Listing the minimal violations

Call two faults **equivalent** if the primitive faults of one can be paired one-to-one with those of the other, each with one of the same signature.
Asked for more than one counterexample, the certifier reports one [minimal violation](#sec-irreducible-faults) of each set of equivalent ones, up to fault weight `K`, so every violating accepted fault of fault weight at most `K` contains a reported fault or one equivalent to it.
A limit on the number of counterexamples stops the search early, and the guarantee then holds only below the fault weight of the last reported fault.

**Every minimal violation is equivalent to one made of kept primitive faults.**
A minimal violation contains neither a primitive fault of zero signature nor two of the same signature: either is a nonzero accepted fault, so by irreducibility it would be the whole fault, whose zero syndrome satisfies the bound.
So its primitive faults have distinct nonzero signatures, and replacing each by the [kept primitive fault](#sec-dropped-signatures) of its signature changes neither its flags nor its syndrome, nor which of its subsets are accepted.
The replacement thus maps the minimal violations onto those made of kept primitive faults, and two faults have the same image exactly when they are equivalent.

**The search reports each minimal violation made of kept primitive faults once.**
As in [the first violation](#sec-first-violation), each such minimal violation of fault weight at most `K` is either a kept primitive fault with zero flags, or contains a heavy one and has fault weight at most `min(K, rank(P) + 1)`.
The search checks each fault of the first kind by itself.
As in the first search, the [residual bound](#sec-syndrome-radius), [flag blocks](#sec-flag-blocks), or [successive maps](#sec-layers) may rule out the second kind altogether.
Otherwise the search [lists each fault of the second kind](#sec-listing-once) once, without excluding replaceable pairs.
It passes each listed fault to the oracle unless the fault satisfies the bound because the product of the representatives of its primitive faults has Pauli weight at most its fault weight ([Checking one fault](#sec-checking-one-fault), case 1), or because its syndrome is zero.
Unlike the search for the first violation, it skips no other fault by its syndrome, since a fault with the syndrome of an earlier violation can violate the bound too.
It reports each fault that the oracle finds violating, and nothing else, so it reports exactly the minimal violations made of kept primitive faults, each once, by increasing fault weight.

<a name="sec-threads"></a>
## Threads

<a name="sec-listing-on-threads"></a>
### Listing class codewords on threads

Only listing class codewords moves to threads, and only when the calling thread, listing the first roots alone, estimates that the listing is costly; that estimate decides only when the listing moves, never what it lists.
A costly listing runs on `SearchTuning.num_threads` threads.
The calling thread expands the class codewords into faults in the order of a listing on one thread, the **serial order**, while the threads list later ones, so the search checks the same faults as on one thread, and its result does not depend on the number of threads.

The search lists the class codewords [root by root](#sec-shared-flags), so its **work items** are the roots.
Each pass over a root starts from the root alone and depends only on what earlier passes over it released, so the listing of a root depends only on the root, and consecutive ranges of roots list the class codewords in the serial order.
The thread runner of [`_threads.py`](../../codes/distance/_threads.py) hands the class codewords of consecutive ranges of roots to the calling thread in the serial order.
A thread's walk pauses after a bounded amount of work, also within a pass over a root, so that the thread checks periodically whether to stop.

Batches of class codewords split only between class codewords, so the expansion pauses at the same faults as on one thread.
If the search ends at a violation (the first, or the one that reaches the limit on counterexamples), the threads can list class codewords after it, which the calling thread never expands.
An exception on a thread, such as a `MemoryError`, can be raised before the calling thread reaches a violation that one thread would have reached first.

<a name="sec-thread-requirements"></a>
### Requirements on threads

Changes to the listing must meet these requirements.
The tests that cite this section check them only on small instances.

- **Expand class codewords only on the calling thread, in the serial order.**
  The table of syndromes, the choices of members that the expansion remembers, and the batches of faults depend on the order of the faults, and [skipping faults](#sec-skipping-listed-syndromes) relies on the table holding the syndrome of each earlier fault.
  On any number of threads, the search must check the same faults, in the same order, as on one thread, unless an exception on a thread ends the listing.
- **Split the listing only between roots, and start each pass over a root with only the root chosen and only its [pair exclusions](#sec-pairs) forbidden.**
  The passes over a root must stay a function of the root, also when a thread pauses within a root.
  So the ranges of roots list the class codewords in the serial order, as [Listing class codewords on threads](#sec-listing-on-threads) shows.
- **Keep each thread's walk by shared flags writing only to its own arrays, and the expansion into faults only to the arrays of the calling thread,** since both run in compiled code without the global interpreter lock while threads list.
  The threads read the rows of the classes, their pair exclusions, the index of their flag bits, and the map of classes by hash, which the lister prepares before the listing and never changes during it.
  The docstring of each function of this package compiled with `nogil=True` says which arrays it writes and cites this section; a test checks the citation.
- **Stop the threads and wait for them whenever a listing ends, also by an exception, and keep the buffered class codewords bounded.**
  The search closes the listing of class codewords of a fault weight whenever it stops taking class codewords from it: at the fault that ends the search, at the end of the listing, or at an exception.
  A thread hands on its class codewords in batches of a bounded number, so that the batches that the thread runner holds take bounded memory, and hands on no empty batch, which would count toward the runner's cap on held batches and stall the threads that list ahead.
- **Call no numba-parallel code on threads, and read the search tuning only on the calling thread.**
  The search reads its number of threads from the search tuning on the calling thread, before it lists, so that a certification lists on the number of threads of the tuning that it runs within.
