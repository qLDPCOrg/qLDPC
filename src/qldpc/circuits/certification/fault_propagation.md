# Exact certification of bounded fault propagation in qLDPC

<a name="sec-scope"></a>
## Purpose and scope

This guide explains how qLDPC's certifier searches for violations of the fault propagation bound and what contributors must preserve when changing the parallel enumeration of class codewords.
It proves that the certifier decides exactly whether a state-preparation circuit has bounded fault propagation.
It also proves that, when asked for more than one counterexample, the certifier reports minimal violations in order of increasing fault weight, one per equivalence class.
The guide also explains how bounded fault propagation differs from fault-tolerant preparation.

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
`F` **violates** the bound if `μ(S F) > |F|`, and fault propagation is **bounded** up to fault weight `K`, a positive integer or ∞, if no nonzero accepted fault of fault weight at most `K` violates it.

<a name="sec-fault-tolerant-preparation"></a>
### Relation to fault-tolerant preparation

Definition 3 in Section 4.2 of Daniel Gottesman, "An Introduction to Quantum Error Correction and Fault-Tolerant Quantum Computation", [arXiv:0904.2557](https://arxiv.org/abs/0904.2557) (2009), defines fault-tolerant preparation for a code that corrects `t` errors.
With `s ≤ t` faults, the preparation circuit must output a state within `s` errors of a properly encoded state, and an ideal decoder must decode the output to the intended state.
Bounded fault propagation instead compares the output with the circuit's noiseless output.
For each accepted fault in the circuit's noise model, the residual weight of the resulting error must be at most the fault weight.
So a certificate does not show that the noiseless output is the intended logical state, or relate `K` to the distance of a code.
Also, an error of CSS weight `s` can act on up to `2 s` qubits, so a residual CSS weight of at most `s` bounds the residual physical weight only by `2 s`.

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

<a name="sec-checking-one-fault"></a>
### Checking one fault

The search uses the minimum-weight oracle `qldpc.codes.distance.CosetLeaderSearch` to decide whether `μ(S F) ≤ |F|` and whether a primitive fault is heavy.
These tests use the syndromes of the current search, which may be [projected onto one sector](#sec-sector-lift).
The method and tuning of the oracle can change the error that it returns and its lower bound, but never whether it finds an error of weight at most the threshold (see the docstring of `qldpc.codes.distance.MinWeightBound`), and only that decides the verdict and the faults that the certifier reports as counterexamples.

Two shortcuts let the search skip the oracle for a fault `F` without hiding a violation.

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

The search designates some members as **start members**.
Normally these are the [heavy primitive faults](#sec-heavy-primitive-fault), but a [CSS search](#sec-sector-lift) can instead start at exceptions to a projection.
Order the members with start members first, and the classes by their first members.
Then the classes with a start member, the **start classes**, come first.
The search lists only the class codewords that start with a start class and chooses one member of each class in turn.
It skips the remaining members of a class only if none chosen so far is a start member and none can be chosen later.
For fault weight two, it chooses two members of a start class in order, the first of them a start member.
This lists each irreducible accepted fault with a start member once, and nothing else.
The search can replace the [walk by shared flags](#sec-shared-flags) with a [join of pairs](#sec-pair-join) at weight four or [matching by set bits](#sec-sparse-matching) at higher weights.

<a name="sec-sparse-matching"></a>
### Matching by set bits

Above weight four, if each flag bit occurs in at most two classes, a bit set in the sum of the chosen classes forces the only remaining class with that bit, if any.
The search then tries a matching rule that also works for keys other than full flags.
Given a weight and an ordered list of binary keys, find all multisets of that many indices whose keys sum to zero, with a limit on the copies of each index and an upper bound on the smallest index.

Consider how to construct a given match one index at a time.
Start with its smallest index, subject to the bound, and remove one copy of that index from the match.
When the sum so far is nonzero, take its lowest set bit.
Among the remaining copies in the match, an odd number must have this bit, so take one copy of the smallest index with that bit.
When the sum is zero but the weight has not been reached, take one copy of the smallest index left in the match.
Stopping at a zero sum would lose matches, for example when projecting keys makes the sum of a proper subset zero.

At each step, try every eligible index in turn.
Forbid its earlier alternatives on the rest of the path, but allow further copies of the chosen index up to its limit.
This enforces exactly the smallest-index choices above, so each matching multiset has one path, even when different indices have equal keys.
At the requested weight, keep only zero sums, sort each match, and order the matches lexicographically.

The Clifford search tries to sort all matches in one block of at most 2¹⁶ rows.
It allows at most 2²² index visits.
If the matcher exceeds any limit, the search discards all matches and runs the [walk by shared flags](#sec-shared-flags) from the first start class.
The experimental Clifford+T search uses the same block and visit limits when it can build its ordinary fallback table.

When that table would exceed its storage limit, the Clifford+T search instead allows several blocks of at most 2¹⁶ matches each.
The first index on a path is the smallest index of its match, even if it occurs again.
The walk finds all matches that start with one index before moving to the next, so the first column is already in order.
Keep all matches with the same first index in the same block.
Every row of one block then precedes every row of the next in lexicographic order, so sorting within each block suffices.
If the matches for a single first index cannot fit in one block, or any other limit prevents completion, the Clifford+T search raises a resource error before returning any rows.

The byte budget covers any new capacities and bit index, the stack, all matches, and temporary arrays for indexing and sorting.
After setup, reserve `3w + 4` eight-byte words per match of weight `w` for the original row, the ordered result, a row in the current block, and sorting scratch.
The same space covers sorting one path at a time during the walk.
To bound the work per visit, the number of 64-bit words per key plus the fault weight must be at most 256.
In the multiple-block mode allow the larger of 2²² visits and one visit per eight-byte word available after setup.
The walk uses one bit index and one visit limit across all depths and blocks.

For classes, the keys are full flags, the first class must be a start class, and each class can occur only once.
Of the matches of weight `w`, keep those whose first `w − 1` classes are independent.
Since all `w` sum to zero, this is equivalent to the full sum being the only nonempty zero sum: a proper zero sum that uses the last class would leave another one that does not.
This gives exactly the class codewords in the order of the walk.

<a name="sec-pair-join"></a>
### Joining pairs at weight four

Four distinct classes with flags that sum to zero form a class codeword.
No singleton or pair sums to zero, since the flags are nonzero and distinct, and a zero triple would leave a zero singleton.
For classes `i < j < k < l`, the sum is zero exactly when the flags of `i, j` sum to those of `k, l`.
The pair matcher in `_xor_join` checks just this equality on packed keys.
The Clifford search supplies the flags as keys and restricts the first index to a start class.

The first class of a codeword is its **root**.
After the walk lists the codewords of the first few roots, drop those classes: every remaining codeword starts later.
Divide the pairs into passes by the low six bits of the hash of their sum.
The hash is linear, so if a class's hash ends in bits `b`, its partners in pass `a` are exactly the other classes whose hashes end in `a XOR b`.
With `s[b]` classes in each group `b`, there are at most `sum_b s[b] s[a XOR b] / 2` unordered distinct pairs in the pass.
This counts both orders before division and may include self-pairs.
By Cauchy-Schwarz the sum before division is at most `sum_b s[b]^2`, since XOR permutes the groups.
So one table sized by half the sum of squares, rounded down, suffices for every pass.

Within a pass visit `j` in decreasing order, inserting all pairs of the pass with `k = j + 1` and `l > k`.
The table now holds exactly the pairs of the pass with `j < k < l`.
For each pair of the pass ending at `j` with start class `i < j`, look up the sum of its flags.
Equal sums belong to the same pass and have the same hash, and the search checks all flag words on a match.
Only the split between the second and third classes can list a given codeword, so sorting the rows gives exactly the walk's order.

To estimate the remaining work, assign each root a weight equal to the number of ways to choose two later classes.
Multiply the work spent on completed roots by the ratio of the total weight of the remaining roots to that of the completed roots.
For `n` classes left, try the join when the remaining work per thread reaches both `SearchTuning.min_fault_pair_probes` and `n` squared.
The latter allows one insertion and one lookup per pair.
The pair table has a separate byte budget, `SearchTuning.max_fault_pair_bytes`; zero disables it.
It covers the chains of pairs and their heads, not the class index, output, or sort.
Across all passes the Clifford search reserves at most 2 MiB of output and allows four chain visits per possible pair `k, l` on average.
The join releases no rows until it finishes.
If the table would exceed the budget or index range, the chains cost too many visits, or the output buffer fills before the last match, the walk handles all remaining roots instead.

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
Take two choices `U` and `U'` of members of the first `ℓ < m` classes of a class codeword, where the search chooses `U` first, and either both or neither contain a start member.
The rule that skips the rest of a class depends only on the member, the later classes, and whether a start member came before, so the search completes both by the same choices `R`.
If `S U = S U'`, each fault `U' + R` has the syndrome of the earlier fault `U + R`, so the search skips them when it has remembered the syndrome of `U`, as it does for a limited number of choices of each class codeword.

The search skips only while the table has had room for every syndrome.
The table then holds, by induction on the listing order, the syndrome of every earlier fault, whether looked up or skipped, so skipping changes neither the faults that the search checks nor the table.
Exactness needs less: the first fault with a given syndrome is never skipped, and the first violation is such a fault.

<a name="sec-sector-lift"></a>
### Separating the X and Z parts of a CSS search

Suppose each generator is pure X or pure Z.
For a given syndrome, let `m_X` be the smallest X weight consistent with its Z checks and `m_Z` the smallest Z weight consistent with its X checks.
Only the X part of the error affects the Z checks, and only the Z part affects the X checks.
The minimizing parts can be combined into one error, and any error has parts at least as heavy as the respective minima.
Thus for CSS weight the residual weight is `max(m_X, m_Z)`.
A fault violates the bound exactly when at least one minimum exceeds the fault weight.
Each **sector** keeps just one set of checks and sets the other syndrome bits to zero.
The omitted part of the error can then be zero, so the same oracle decides whether the sector's minimum exceeds the fault weight.

**The least flag mask.**
In each sector, keeping only a subset `M` of the flags can reduce the number of distinct signatures.
Write a projected signature as `(p ∩ M, t)`, where `p` is the set of flags flipped by a primitive fault and `t` is its syndrome in this sector.
Call `M` valid if every nonzero projected signature has a **clean lift**: an original primitive fault with that projection that flips no dropped flag.
This includes signatures with only flags or only syndrome.

Start with `M` empty.
For each current nonzero signature, choose a primitive fault with that projection that flips as few flags as possible, breaking ties in DEM order.
Add all flags flipped by these choices to `M` and repeat until nothing changes.
Each nonfinal round adds at least one flag, and when the process stops the choices are clean lifts.

To reuse work across rounds, group the distinct full flag patterns by sector syndrome `t` in order of first occurrence.
If `p ∩ M` itself occurs in the group, it is contained in every pattern with that projection, so the lightest choice adds no flags.
Include the empty pattern in the zero-syndrome group to skip the zero signature by the same test.
This extra pattern is only for growing the mask, never for lifting a fault.

Every added flag is necessary.
Suppose a valid mask `N` contains the current `M`, and a choice flips `p`.
Its projection onto `N` is still nonzero, so some primitive fault flips exactly `p ∩ N` with the same `t`.
That clean lift was also eligible at `M`, so `p ∩ N` cannot be smaller than `p`.
Thus `N` contains `p`, and by induction the final mask is contained in every valid mask.
It also minimizes the number of distinct nonzero projected signatures among valid masks: dropping more coordinates can only merge signatures or send them to zero.

**Preserving the minimum.**
An accepted violation projects to a violation in a sector whose minimum exceeds the fault weight.
Indeed, the retained flags still sum to zero, and dropping zero signatures and cancelling equal projected signatures in pairs preserves the projected syndrome without increasing the fault weight.
Conversely, distinct projected signatures lift to distinct original DEM indices.
An accepted projected fault therefore lifts to an accepted fault of the same weight: the retained flags sum to zero and each lift leaves the dropped flags zero.
Its syndrome in the sector is unchanged, so a projected violation lifts to a violation.

**Sparse exceptions for a single counterexample.**
A few missing lifts after the first round can force many more flags in later rounds.
Instead of closing the first mask, called the seed, one can run two searches in the sector:

1. Search only the nonzero seed signatures with clean lifts.
2. Call a primitive fault an **exception** if its seed projection is nonzero but lacks a clean lift.
   Keep the full flags and the sector syndrome, retaining one primitive fault per distinct signature with nonzero flags.
   Even a zero seed projection can be needed as a partner to cancel dropped flags.
   A primitive fault with zero full flags is never an exception and cannot belong to a larger irreducible accepted fault.

Take a smallest original violation and a sector in which it violates.

- **No exception:** Its seed projection gives a violation in the first search after dropping zeros and cancelling pairs.
  It cannot have become lighter or reducible, since a smaller violation would lift to a smaller original violation.
- **At least one exception:** In the second search it still has distinct signatures: cancelling a repeated pair would give a smaller violation with the full flags.
  Replacing each primitive fault by the retained one preserves the flags, the sector syndrome, and exception membership.
  It therefore preserves irreducibility and gives a violation containing both an exception and a [heavy primitive fault](#sec-heavy-primitive-fault), not necessarily the same member.

Thus the full-flag search may start at all retained exceptions, including light ones, or at all retained heavy primitive faults.
It uses the smaller set, preferring exceptions on ties.
Starting at heavy faults when they are scarce avoids listing cycles made entirely of light faults.
Both searches lift their hits without changing the fault weight, so neither can report a spurious violation.
This argument needs only one lift per hit; [listing all lightest violations](#sec-minimum-listing) instead uses valid masks or the original joint search.

**Choosing the searches.**
The search skips projection for mixed generators or a fault weight bound of at most two.
It uses the least masks if the two sectors together reduce the number of signatures.
Otherwise, for a single counterexample, it uses the seeds if both conditions hold:

- The clean signatures plus the retained exceptions are fewer than the original signatures.
- The number of retained exceptions is at most one eighth of the original count.

This heuristic discounts partners but limits starts that may need to try the full set of partners.
In all other cases it searches the original signatures.

The search checks all projections at each fault weight before moving to the next.
The [fault weight bound](#sec-fault-weight-bound) for the original flags suffices throughout, since deleting rows and columns cannot increase rank.
In particular, the rank of the seed projection need not bound that of the search with full flags.
Before reporting a projected violation, the search checks the lifted fault against the original flags and calls the oracle on the full original syndrome for the reported bound and representative.
The ordinary and projected searches can break ties differently, so the memory limit never enters this choice.
For a single counterexample, the searches split the limit equally between their independent syndrome tables, with at least one row per table even if its share is smaller.

<a name="sec-first-violation"></a>
### The first violation has the smallest fault weight

With [CSS projections](#sec-sector-lift), it suffices that one search lists a smallest violation, as proved above.

The search checks the kept primitive faults with zero flags, then the [listed faults](#sec-listing-once) of fault weight 2, 3, and so on, up to `min(K, rank(P) + 1)`, and reports the first violation, which is accepted.
A violating accepted fault of the smallest fault weight is [irreducible](#sec-irreducible-faults), stays such a fault when each primitive fault is replaced by the [kept primitive fault](#sec-dropped-signatures) of its signature, and is a primitive fault with zero flags or [contains a heavy one](#sec-heavy-primitive-fault), with [fault weight at most `rank(P) + 1`](#sec-fault-weight-bound).
So the search checks it, and no violation of a smaller fault weight exists for it to report first.
If the search finds no violation, no violating accepted fault of fault weight at most `K` exists, so fault propagation is bounded up to fault weight `K`.

<a name="sec-all-violations"></a>
### Listing the minimal violations

Two faults are **equivalent** if their primitive faults can be paired one-to-one so that the two members of each pair have the same signature.
When asked for more than one counterexample, the certifier reports one [minimal violation](#sec-irreducible-faults) per equivalence class up to fault weight `K`.
Thus every violating accepted fault of fault weight at most `K` contains a reported fault or one equivalent to it.
If the search stops at the limit on counterexamples, this guarantee holds only below the fault weight of the last reported fault.

**Every minimal violation is equivalent to one made of kept primitive faults.**
A minimal violation contains neither a primitive fault of zero signature nor two of the same signature: either is a nonzero accepted fault, so by irreducibility it would be the whole fault, whose zero syndrome satisfies the bound.
So its primitive faults have distinct nonzero signatures, and replacing each by the [kept primitive fault](#sec-dropped-signatures) of its signature changes neither its flags nor its syndrome, nor which of its subsets are accepted.
The replacement thus maps the minimal violations onto those made of kept primitive faults, and two faults have the same image exactly when they are equivalent.

**Listing with the original signatures reports each minimal violation made of kept primitive faults once.**
As in [the first violation](#sec-first-violation), each such minimal violation of fault weight at most `K` is either a kept primitive fault with zero flags, or contains a heavy one and has fault weight at most `min(K, rank(P) + 1)`.
The search checks each fault of the first kind by itself, and [lists each fault](#sec-listing-once) of the second kind once.
It leaves out faults that satisfy the bound because the product of the representatives of their primitive faults has Pauli weight at most their fault weight ([Checking one fault](#sec-checking-one-fault), case 1), or because their syndrome is zero.
At a fixed fault weight, faults with the same syndrome have the same residual weight, so one oracle answer suffices for all of them.
Starting at the first violation in a batch, the search takes a block of consecutive rows and groups them by syndrome.
If the current listing has room for `r` more violations, it groups at most `r` rows at a time.
Within that block it reuses each answer for all matching rows and reports every violating fault in the original order.
It reports each fault that the oracle finds violating, and nothing else, so it reports exactly the minimal violations made of kept primitive faults, each once, by increasing fault weight.

<a name="sec-minimum-listing"></a>
### Recovering the lightest violations from the CSS sectors

When no primitive fault with zero flags violates the bound, the certifier can use the [verified CSS projections](#sec-sector-lift) to list the lightest violations.
It searches both sectors by increasing fault weight until it finds a violation or proves the list empty.
Suppose the first violating weight is `m`.

Every original violation of weight `m` projects in at least one sector to a violation with **`m` distinct nonzero signatures**.
Otherwise deleting zero signatures or cancelling equal pairs in the violating sector would give a violation of smaller weight.
Its verified lift would contradict the minimality of `m`.
For the same reason the projected violation cannot contain a smaller violation, so the sector listing finds it.

For each such projected violation, take all ways to choose one kept original primitive fault for each projected signature.
The chosen primitive faults are distinct because their projected signatures are distinct.
Keep exactly the combinations whose original flags sum to zero.
They still violate the bound in this sector, so each is an original violation of weight `m` and hence minimal.
The search checks the original syndrome and reports a combination only once even if both sectors find it.

For a limit of `C` counterexamples, it suffices to consider the first `C` projected violations of weight `m` in **each** sector.
Within a sector they have distinct verified lifts, so if the sector has that many violations the combined list has at least `C` entries.
Lifts in different sectors can coincide, so the second sector may need the full limit even if only one more entry is needed.

The Cartesian product of matching original primitive faults can be large, even if most combinations fail the flag check.
The search charges `m` primitive visits per combination, including rejected ones, and stops before expanding a product that would exceed its budget.
Each product costs at least `m`, since each projected signature has a verified lift.
With `b` visits left, requesting at most `floor(b / m) + 1` projected violations therefore suffices to detect exhaustion.
On exhaustion it keeps the prefix already found and finishes weight `m` with the original signatures, skipping duplicates.
Requesting up to `C` original violations still suffices: every skipped entry is already in the prefix.

At higher weights an original minimal violation can shrink under projection, so the search always lists these weights with the original signatures.

<a name="sec-threads"></a>
## Threads

<a name="sec-listing-on-threads"></a>
### Listing class codewords on threads

Only the walk by shared flags moves to threads.
The calling thread lists the first roots alone and estimates the work left.
It uses this estimate to decide whether to [join pairs](#sec-pair-join) on the calling thread and, if the join does not finish the listing, whether to run the remaining walk on `SearchTuning.num_threads` threads.
Neither choice changes the order or content of the listing.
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
- **Split the listing only between roots, and start each pass over a root with only the root chosen and no class forbidden.**
  The passes over a root must stay a function of the root, also when a thread pauses within a root.
  So the ranges of roots list the class codewords in the serial order, as [Listing class codewords on threads](#sec-listing-on-threads) shows.
- **Keep each thread's walk by shared flags writing only to its own arrays, and the expansion into faults only to the arrays of the calling thread,** since both run in compiled code without the global interpreter lock while threads list.
  The threads read the rows of the classes, the index of their flag bits, and the map of classes by hash, which the lister builds once and never changes.
  The docstring of each function of this package compiled with `nogil=True` says which arrays it writes and cites this section; a test checks the citation.
- **Stop the threads and wait for them whenever a listing ends, also by an exception, and keep the buffered class codewords bounded.**
  The search closes the listing of class codewords of a fault weight whenever it stops taking class codewords from it: at the fault that ends the search, at the end of the listing, or at an exception.
  A thread hands on its class codewords in batches of a bounded number, so that the batches that the thread runner holds take bounded memory, and hands on no empty batch, which would count toward the runner's cap on held batches and stall the threads that list ahead.
- **Call no numba-parallel code on threads, and read the search tuning only on the calling thread.**
  The search reads its number of threads from the search tuning on the calling thread, before it lists, so that a certification lists on the number of threads of the tuning that it runs within.
