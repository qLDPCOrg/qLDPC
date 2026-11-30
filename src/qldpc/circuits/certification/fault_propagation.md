# Exact certification of bounded fault propagation in qLDPC

<a name="sec-scope"></a>
## Purpose and scope

A noisy Clifford circuit that prepares a stabilizer state has bounded fault propagation if every fault has [residual weight](#sec-syndromes) at most its fault weight.
Bounded fault propagation is a sufficient criterion for fault-tolerant state preparation (Definition 3 in Section 4.2 of [arXiv:0904.2557](https://arxiv.org/abs/0904.2557)): a few faults can leave only correspondingly few errors on the prepared state.
This guide, for contributors, explains why the certifier can decide this exactly, and how it searches for a violation.
In outline, the search lists the irreducible accepted faults that contain a heavy primitive fault, by increasing fault weight up to `rank(P) + 1`, checks each with a minimum-weight oracle, and reports the first violation, which has the smallest fault weight; the definitions and facts below make these terms precise.

<a name="sec-definitions"></a>
## Definitions

<a name="sec-faults"></a>
### Faults, primitive faults, and acceptance

An **error mechanism** is one error instruction of the detector error model (DEM) that the certifier returns: that of the circuit with any flag detectors, and with one noiseless detector for each stabilizer of the prepared state.
A **fault** `F` is a set of error mechanisms, written as a vector in `GF(2)^N`, and its **fault weight** `|F|` is their number.
A **primitive fault** `j` is a single error mechanism, and a fault **contains** its primitive faults and the faults made of them.
Let `P` be the binary matrix whose entry is 1 if a primitive fault flips a post-selection detector.
The **flags** of `F` are `P F`, and `F` is **accepted** if `P F = 0`, so the accepted faults are the codewords of the code with parity checks `P`.

<a name="sec-syndromes"></a>
### Syndromes and Pauli weight

Let `g_1, ..., g_n` generate the stabilizer group of the prepared state on `n` output qubits.
Entry `i` of the **syndrome** of a Pauli error is 1 if the error anticommutes with `g_i`, and two errors are **equivalent**, leaving the same state, exactly when their syndromes agree.
Column `j` of the **fault syndrome matrix** `S` is the syndrome `s_j` of the error that primitive fault `j` leaves on the output qubits, so a fault `F` leaves an error of syndrome `S F`.
The **Pauli weight** of an error is its **physical weight**, the number of qubits that it acts on, or its **CSS weight** `max(|x|, |z|)`, for its X and Z supports `x` and `z`.
Let `μ(s)` be the smallest Pauli weight of an error with syndrome `s`, so that the **residual weight** of `F` is `μ(S F)`.
`F` **violates** the bound if `μ(S F) > |F|`, and fault propagation is bounded up to fault weight `K`, a positive integer or ∞, if no nonzero accepted fault of fault weight at most `K` violates it.

<a name="sec-facts"></a>
## Facts that the search relies on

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

<a name="sec-fault-weight-bound"></a>
### Irreducible accepted faults have fault weight at most `rank(P) + 1`

The accepted faults that `F` contains are the null vectors of the columns `P[:, F]` of its primitive faults, so `F` is an irreducible accepted fault exactly when the all-ones vector spans that null space, and rank-nullity then gives `|F| = rank(P[:, F]) + 1 ≤ rank(P) + 1`.
So no fault above `min(K, rank(P) + 1)` needs checking, and for a finite `K` the search computes the rank only up to `K - 1`.

<a name="sec-dropped-signatures"></a>
### Duplicate and zero signatures can be dropped

The **signature** of a primitive fault is the pair of its flags and its syndrome, and the flags and syndrome of a fault depend only on the signatures of its primitive faults.
Dropping a primitive fault of zero signature, or two of equal signatures, from a violating accepted fault leaves a lighter one.
So the search keeps one primitive fault for each distinct nonzero signature, the **kept primitive faults**, whose flags still have rank `rank(P)`.

<a name="sec-search"></a>
## The search

<a name="sec-checking-one-fault"></a>
### Checking one fault

The search decides exactly whether `μ(S F) ≤ |F|`, and whether a primitive fault is heavy, with the minimum-weight oracle `qldpc.codes.distance.CosetLeaderSearch`.
The method and tuning of the oracle can change the error that it returns and its lower bound, but never whether it finds an error of weight at most the threshold (see the docstring of `CosetLeaderSearch`), and only that decides the verdict and the smallest violating fault.
To choose the default Pauli weight, the certifier tests whether the prepared state is **CSS**, generated by stabilizers without Z parts and stabilizers without X parts.
With `W_X` and `W_Z` the X and Z parts of `g_1, ..., g_n`, these two kinds of stabilizers span `n - rank(W_Z)` and `n - rank(W_X)` dimensions and meet only in the identity, so the state is CSS exactly when `rank(W_X) + rank(W_Z) = n`.

The search skips the oracle for a fault `F` in two cases, neither of which can hide a violation.

1. It keeps a Pauli error with syndrome `s_j`, a **representative**, for each primitive fault `j`, and `F` satisfies the bound if the product of the representatives of its primitive faults has Pauli weight at most `|F|`.
2. It remembers the syndrome of each fault that it lists, in a table that grows within the memory limit, up to `2^31` syndromes.
   If a fault `G` listed earlier has the syndrome `S F`, then `|G| ≤ |F|`, since faults come by increasing fault weight, so either `G` violated the bound and the search stopped there, or `μ(S F) = μ(S G) ≤ |G| ≤ |F|`.
   A full table takes no more syndromes, so the search may check some syndromes more than once.

<a name="sec-listing-once"></a>
### Listing each irreducible accepted fault once

In this section, faults contain only [kept primitive faults](#sec-dropped-signatures).
A primitive fault with zero flags is an irreducible accepted fault by itself, and no larger one contains it.
A **flag class**, or class, is the set of kept primitive faults with the same nonzero flags, its **members**.
Two members of one class form an irreducible accepted fault of fault weight two, so a larger irreducible accepted fault has at most one member of each class.
Call classes, or a fault, **independent** if their flags are linearly independent, and call `m ≥ 3` distinct classes a **class codeword** if their flags sum to zero and every proper nonempty subset of them is independent.
Choosing one member of each class of a class codeword gives each irreducible accepted fault of fault weight `m ≥ 3` exactly once.

Only a fault that [contains a heavy primitive fault](#sec-heavy-primitive-fault) can violate the bound.
The search orders the kept primitive faults with nonzero flags heavy first, lists the members of each class in this order, and orders the classes by their first members.
So the classes that contain a heavy primitive fault, the **start classes**, come first, and their heavy members, which the code calls the **start members**, come first in them.
The search lists only the class codewords that start with a start class, chooses one member of each of their classes in turn, and skips the rest of a class as soon as every member chosen so far is light and every member that it could still choose, in this class or a later one, is light.
For fault weight two, it chooses two members of a start class in order, the first of them heavy.
This lists each irreducible accepted fault that contains a heavy primitive fault once, and nothing else.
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
The walk chooses the bit set by the fewest classes after `r`, and the lowest of these.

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
A pass **keeps** the class codewords that it finds in an array of `D ≥ 2` rows, outside the memory limit, and when it ends, sorts them in lexicographic order and **releases** them to be expanded into faults.
The roots come in order, and each is the first class of its class codewords, so the search releases all its class codewords in lexicographic order.
The result depends on the listing only through this sequence (see [threads](#sec-listing-on-threads)), and a fixed order keeps the reported fault the same between versions of qLDPC.

**Roots with many class codewords.**
Before it examines a class that could complete a class codeword, the walk makes room: if the array is full, it **halves** it, keeping the first `⌊D/2⌋` sorted rows, and from then on keeps only the class codewords before the first one dropped, its **ceiling**.
A later pass over a root keeps only the class codewords after its **floor**, the last one released before.
The floor and the ceiling never change which states a pass visits, so the pass still finds each class codeword once, and since a halving drops exactly the rows at or after its new ceiling, the array always holds exactly the class codewords found so far between the floor and the current ceiling.
So each pass releases the next class codewords of the root in order, at least `⌊D/2⌋` of them if it halved, and the root is done after a pass that did not halve.

**The probes.**
The walk finds the class `z` with flags `σ(A) + f(x)` by probing the **map of classes by hash**, keyed by a 64-bit hash of the flags that is linear, so that it gets the hash of `σ(A) + f(x)` by adding that of `f(x)` to that of `σ(A)`.
A probe that finds no class rules out a class codeword; otherwise the walk compares flags in full and applies the checks of the definition above, so most candidates cost only a probe.

<a name="sec-skipping-listed-syndromes"></a>
### Skipping faults whose syndromes are listed

Many faults share their syndromes, so the table of syndromes leaves out most of the faults that the search lists ([Checking one fault](#sec-checking-one-fault), case 2), and the search skips many of them without looking them up.
Take two choices `U` and `U'` of members of the first `ℓ < m` classes of a class codeword, where the search chooses `U` first, and either both or neither contain a heavy primitive fault.
The rule that skips the rest of a class depends only on the member, the later classes, and whether a heavy member came before, so the search completes both by the same choices `R`.
If `S U = S U'`, each fault `U' + R` has the syndrome of the earlier fault `U + R`, so the search skips them when it has remembered the syndrome of `U`, as it does for a limited number of choices of each class codeword.
The members of one class have distinct syndromes, so nothing of fault weight two is skipped.

While the table has had room for every syndrome, it holds, by induction on the listing order, the syndrome of every earlier fault, whether looked up or skipped, so skipping changes neither the faults that the search checks nor the table.
The search skips only then, to keep the checked faults the same.
Exactness needs less: the first fault with a given syndrome is never skipped, and the first violation is such a fault.

<a name="sec-first-violation"></a>
### Why the first violation has the smallest fault weight

The search checks the kept primitive faults with zero flags, then the [listed faults](#sec-listing-once) of fault weight 2, 3, and so on, up to `min(K, rank(P) + 1)`, and reports the first violation, which is accepted.
A violating accepted fault of the smallest fault weight is [irreducible](#sec-irreducible-faults), stays one when each primitive fault is replaced by the [kept primitive fault](#sec-dropped-signatures) of its signature, and is a primitive fault with zero flags or [contains a heavy one](#sec-heavy-primitive-fault), with [fault weight at most `rank(P) + 1`](#sec-fault-weight-bound).
So the search checks it, and no violation of a smaller fault weight exists for it to report first.
If the search finds no violation, no violating accepted fault of fault weight at most `K` exists, so fault propagation is bounded up to fault weight `K`.

<a name="sec-physical-errors"></a>
### Physical errors

A **physical error** is a case of the noise of first order in its parameters, such as the X error of an `X_ERROR(p)`; a Y error made by an `X_ERROR(p)` and a `Z_ERROR(q)` counts as two.
If independent errors are written as separate noise instructions, rather than as one channel such as `PAULI_CHANNEL_1(p(1-q), pq, q(1-p))`, then `t` physical errors act as a fault of fault weight at most `t`, since Stim merges physical errors with the same effect into one mechanism, and every fault of fault weight `t` arises from `t` physical errors.
So the smallest fault weight of a violating accepted fault is the smallest number of physical errors that together pass post-selection and violate the bound.

<a name="sec-threads"></a>
## Threads

<a name="sec-listing-on-threads"></a>
### Listing class codewords on threads

A listing of class codewords counts its **work** in units of a probe of the [map of classes by hash](#sec-shared-flags).
The walk counts one unit for each bit of `σ(A)` that it examines to choose a bit, and for each class after `r` with bit `b` that it examines, including those that it skips as chosen or forbidden.
The walk tests whether a class is independent of the classes chosen before it by reducing its flags against theirs.
It counts `64` units for each such reduction: that of the root at the start of each pass, and that of each candidate, whether the candidate gives a child, is found dependent, or completes a class codeword.
This count estimates the time of the walk; it decides only when a listing moves to threads and when a thread pauses, never what the walk lists.
A listing is **costly** if, once the calling thread, listing alone, has done a fixed amount of work for each thread, at least as much work for each thread is estimated to be left, as described below.
A costly listing runs on `SearchTuning.num_threads` threads.
Only listing class codewords moves to threads, since it takes most of the lister's time.
The calling thread expands the class codewords into faults in the order of a listing on one thread, the **serial order**, while the threads list later ones, so the search checks the same faults as on one thread, and its result does not depend on the number of threads.

The search lists the class codewords [root by root](#sec-shared-flags), so its **work items** are the roots.
Each pass over a root starts from the root alone and depends only on what earlier passes over it released, so the listing of a root and its work depend only on the root, and consecutive ranges of roots list the class codewords in the serial order.
The search **weighs** each root `r` by `C(q - 1 - r, m - 2)`, for `q` classes and fault weight `m`: the number of choices of the classes of a class codeword with root `r` other than the root and the one that the walk finds by a probe.

The calling thread first lists the first roots alone, however costly the first one is, in ranges of 1, 2, 4, and more roots, until it has done that fixed work for each thread.
If the work left, estimated as its work times the ratio of the weights of the other roots to those of its own, is less than that for each thread, it lists the other roots alone too.
Otherwise the listing is costly, and the other roots move to threads.
The **thread runner** of `qldpc/codes/distance/_threads.py` hands the class codewords of consecutive ranges of these roots to the calling thread in the serial order.
A thread's walk pauses after a bounded amount of work, also within a pass over a root, so that the thread checks periodically whether to stop.

Batches of class codewords split only between class codewords, so the expansion pauses at the same faults as on one thread.
The threads can list class codewords after the first violation, which the calling thread never expands.
An exception on a thread, such as a `MemoryError`, can be raised before the calling thread reaches a violation that one thread would have found first.

<a name="sec-thread-requirements"></a>
### Requirements on threads

Changes to the listing must keep these requirements.
The tests that cite this section check them on small instances, and review checks what these tests miss.

- **Expand class codewords only on the calling thread, in the serial order.**
  The table of syndromes, the choices of members that the expansion remembers, and the batches of faults depend on the order of the faults, and [skipping faults](#sec-skipping-listed-syndromes) relies on the table holding the syndrome of each earlier fault.
  On any number of threads, the search must check the same faults, in the same order, as on one thread, unless an exception on a thread ends the listing.
- **Split the listing only between roots, and start each pass over a root with only the root chosen and no class forbidden.**
  The passes over a root must stay a function of the root, also when a thread pauses within a root.
  So the ranges of roots list the class codewords in the serial order, as [Listing class codewords on threads](#sec-listing-on-threads) shows.
- **Keep each thread's walk by shared flags writing only to its own arrays, and the expansion into faults only to the arrays of the calling thread,** since both run in compiled code without the global interpreter lock while threads list.
  The threads read the rows of the classes, the index of their flag bits, and the map of classes by hash, which the lister builds once and never changes.
  The docstring of each function of `_fault_search.py` compiled with `nogil=True` says which arrays it writes.
- **Stop the threads and wait for them whenever a listing ends, also by an exception, and keep the buffered class codewords bounded.**
  The search closes the listing of class codewords of a fault weight whenever it stops taking class codewords from it: at a violation, at the end of the listing, or at an exception.
  A thread hands on its class codewords in batches of a bounded number, and no empty batch, so that the batches that the thread runner holds take bounded memory.
- **Call no numba-parallel code on threads, and read the search tuning only on the calling thread.**
  The search reads its number of threads from the search tuning on the calling thread, before it lists, so that a certification lists on the number of threads of the tuning that it runs within.
  The docstring of each function of this package compiled with `nogil=True` cites this section, which a test checks.
