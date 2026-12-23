# Connected-cluster distance search in qLDPC

<a name="sec-scope"></a>
## Purpose and scope

This guide explains why a search for a lightest nontrivial word can restrict its attention to connected supports.
It proves the minimum-weight guarantees for distance searches and for queries with a given syndrome.
For contributors, it maps each heuristic to the decision it controls, its inputs, and its module, and lists the [correctness requirements](#sec-requirements) for changes to the search.

<a name="sec-algorithm"></a>
## The connected-cluster algorithm

<a name="sec-problem"></a>
### The distance problem

Let `H` and `G` be binary matrices with `rowspan(G) ⊆ ker(H)`.
The vectors in `ker(H)` are **words**.
A word outside `rowspan(G)` is a **witness**.
The distance of the pair is the weight of a lightest witness:

$$
d(H, G) = \min \{ \mathrm{wt}(x) : Hx = 0,\; x \notin \mathrm{rowspan}(G) \}.
$$

Coordinates are **variables**, and the rows of `H` are **checks**.
The **support** of a vector is the set of its nonzero variables, and its **syndrome** is the set of its **unsatisfied** checks, those with an odd number of variables in the support.

For a CSS stabilizer code with checks `H_X` and `H_Z`, solve this problem in two **sectors**:

- In the X sector, the words are in `ker(H_Z)` and the witnesses are the X-type logical operators outside `rowspan(H_X)`.
- In the Z sector, the words are in `ker(H_X)` and the witnesses are the Z-type logical operators outside `rowspan(H_Z)`.

The code distance is the smaller of `d(H_Z, H_X)` and `d(H_X, H_Z)`.
For a CSS subsystem code with gauge generators `G_X` and `G_Z` and stabilizers `S_X` and `S_Z`, use `(S_Z, G_X)` and `(S_X, G_Z)` instead.
The witnesses are then dressed logical operators.

A classical code has one sector: `H` is its parity-check matrix and `G` is empty.
The search for a qubit code that is not CSS also has one sector ([Qubit codes that are not CSS](#sec-non-css)).

<a name="sec-connectivity"></a>
### Minimum-weight witnesses are connected

**Lemma.**
Let `x` be a witness of minimum weight.
Its support is connected in the Tanner graph of `H`, which joins each check to its variables, and no restriction of `x` to a proper nonempty subset of its support, equal to `x` there and zero elsewhere, is in `ker(H)`.

*Proof.*
No check holds variables of two components of the support, so the restrictions of `x` to the components are in `ker(H)`; they sum to `x`, so not all are in `rowspan(G)`, and one of them is a witness, which by minimality is `x` itself.
If a restriction `y` to a proper nonempty subset were in `ker(H)`, then `y` and `x + y` would be lighter words that sum to `x`, so one of them would be a lighter witness. ∎

The second part of the lemma says that `x` is irreducible: it is not the sum of two nonzero words of `ker(H)` with disjoint supports.
The lemma is due to Dumer, Kovalev, and Pryadko ([references](#sec-references)): Theorem 1 of their 2013 paper states its first part for the minimum-weight words of a linear code, their 2015 paper defines irreducible Pauli operators, and Lemma 3 of their 2017 paper states that a minimum-weight word of a linear code is irreducible.
Lemma 2 of Okada and Kasai states both parts for one witness in `ker(H)` outside `rowspan(G)`, with the proof above.
The proof holds for every witness of minimum weight, which [Symmetries](#sec-symmetries) uses.

<a name="sec-depth-first-search"></a>
### The depth-first search

Each variable has a **rank**, its position in an order that [Symmetries](#sec-symmetries) chooses.
The search looks for witnesses of weight at most a **weight limit** `W`.
A **state** is a support `S` with a set `F` of **forbidden** variables, and the search from a **root** `r` starts at `S = {r}`, with every variable of lower rank forbidden.
At a state whose syndrome is empty, the search reports `S` if it is the support of a witness, and goes no deeper.
At any other state, it picks an unsatisfied check `c` with the fewest **available** variables, those in neither `S` nor `F`, and searches the **children** `S ∪ {v}`, for the available `v` of `c`, depth first.
Once it leaves the subtree of a child, it forbids the variable of that child in the later children, which are its later **siblings**.
Since an unsatisfied check holds a variable of `S`, every support that the search visits is connected, and since the variables of earlier siblings are forbidden, none recurs.

The children come in decreasing order of repair ([Pruning](#sec-pruning)).
The order does not affect completeness, and is a heuristic of `_connected_cluster/search.py`: the child with the largest repair satisfies the most check weight, and its variable is then forbidden in all its later siblings, which can help prune them.

**Completeness.**
Let `x` be a witness of minimum weight at most `W`, and `r` its variable of lowest rank.
Take a state of the search from `r` with `S ⊊ supp(x)` and `F ∩ supp(x) = ∅`, such as `S = {r}`.
By the lemma, the syndrome of `S` is not empty, and every check holds an even number of the variables of `supp(x)`, so each unsatisfied check, such as the check `c` on which the search branches, holds an available variable of `supp(x) \ S`.
The child of the first such variable of `c` is another state of this kind, since the variables of its earlier siblings lie outside `supp(x)`.
So the search reaches `supp(x)`, unless it reports another witness first.
Pruning keeps these states: its bounds hold for any state that a witness of weight at most `W` extends, and it forbids only variables that no such witness holds.
The overlap cuts are the exception, and [Pruning](#sec-pruning) shows that they keep the states of one witness of minimum weight.

Let `q` be the largest weight of a check.
Each unsatisfied check offers at most `B` children, where `B = q - 1`, or `B = 2(q - 1)` in the problems of [Qubit codes that are not CSS](#sec-non-css).
Count supports separately for each starting value of the root variable: one value in a binary problem and three for a qubit code that is not CSS.
For `B > 1` and weight limit `W ≥ 1`, each starting value gives at most `1 + B + ... + B^(W - 1)` supports, of order `B^(W - 1)`.
For `B = 1` the bound is `W` supports per starting value, and for `B = 0` only the initial support.
[Pruning](#sec-pruning) can reduce these counts.
In practice, the cost of successive [weight limits](#sec-search-to-distance) often grows by roughly a constant factor, so sparse checks or a small distance matter for speed.

The search combines these published techniques ([references](#sec-references)):

- the irreducible-cluster technique of Dumer, Kovalev, and Pryadko (2017), which grows each support through the checks that it leaves unsatisfied, as in their 2014 paper, and which dist-m4ri and qLDPC call the connected-cluster algorithm;
- the branch and bound of Okada and Kasai (Algorithm 2 in Section V) and of Lee et al. (Appendix B).

<a name="sec-pruning"></a>
### Pruning

At a state with `s` variables, a **completion** is a set `T` of available variables such that `S ∪ T` is the support of a witness, and the search prunes the state if it proves that every completion has more than `W - s` variables.
Every unsatisfied check holds an odd number of the variables of `S` and an even number of those of `S ∪ T`, so it holds a variable of `T`.
So `T` is a **hitting set** of the available variables of the unsatisfied checks, and `|T| ≥ Y` for any feasible solution of the dual of the hitting-set problem: weights `y_c ≥ 0` on the unsatisfied checks, with sum `Y`, such that the checks that hold any one available variable weigh at most one in total.

- The bound `b1` of Okada and Kasai takes `y_c = 1/Δ`, where `Δ` is the largest number of checks of a variable.
- qLDPC takes `y_c = 1/m_c`, where the **overlap** of a variable is the number of unsatisfied checks that hold it, and `m_c` is the largest overlap of an available variable of `c`.
  An available variable of overlap `k` lies in `k` checks with `m_c ≥ k`, whose weights total at most one.
  These weights are at least those of `b1`, since `m_c ≤ Δ`.
  With them, `⌈Y⌉` is the fractional cover bound that dist-m4ri's option `cc_prune=2` uses to prune, and that its documentation proves valid ([references](#sec-references)).

The weights are integers in units of `1 / lcm(1, ..., Δ)`, so that comparisons are exact; if `lcm(1, ..., Δ)` exceeds `2**40`, the unit is `2**-40`, and the weights round down, which keeps them feasible.

**Forbidding variables for a subtree.**
The **repair** `R_v` of an available variable `v` is the total weight of the unsatisfied checks that hold `v`.
A completion `T` that holds `v` must cover the total weight `Y`, of which `v` covers `R_v` and each other variable at most one, so `|T| ≥ 1 + Y - R_v`.
If this exceeds `W - s`, no completion within the limit holds `v`, and otherwise `v` is **viable**.
A completion `T` of a descendant `S ∪ A` gives the completion `A ∪ T` of `S`, so the search forbids each variable that is not viable at `S` throughout the subtree of `S`.
A variable outside the unsatisfied checks has a repair of zero, so if `1 + Y > W - s`, the subtree uses only viable variables of unsatisfied checks.
The search prunes the state if `Y > W - s` or an unsatisfied check has no viable variable, and otherwise branches on the check with the fewest.
Forbidding variables can lower the `m_c` in the subtree, which raises the weights there, and so prunes more.
Setting `restrict_viable_symbols` of `SearchTuning` in `_tuning.py` to `False` turns this forbidding off.
The search then prunes a state if `Y > W - s` or an unsatisfied check has no available variable, and otherwise branches on the unsatisfied check with the fewest available variables.
It stays exact, since the completeness argument of [The depth-first search](#sec-depth-first-search) holds with fewer forbidden variables.

Before it enters a child, the search applies the cheaper `b1`: it skips the child if the unsatisfied checks of the child outnumber `Δ(W - s - 1)`.

Forbidding the variables that are not viable is reduced-cost fixing, a technique of integer programming since the early 1980s, as in Crowder, Johnson, and Padberg ([references](#sec-references)).
In the hitting-set problem, the reduced cost of `v` is `1 - R_v`: its cost, one, minus its repair.
So `v` is viable exactly if `Y` plus its reduced cost is at most `W - s`.
Yamagishi, Fampa, and Lee show that this fixing is valid for set covering, a form of the hitting-set problem, with any feasible dual solution, not only an optimal one ([references](#sec-references)).
qLDPC's weights `y_c = 1/m_c` are a feasible dual solution.

**Overlaps with known words.**
The bounds above hold for every witness that extends a state.
The search also forbids variables by a rule that holds only for one witness, chosen as follows.
Order the witnesses of minimum weight lexicographically by their supports, each listed in increasing rank, and call the first one the **canonical** witness `x*`.
Let `g` be a **known word**: a row of `G`, which is in `rowspan(G)`, so that `x + g` is a witness whenever `x` is.
Then `wt(x + g) = wt(x) + |g| - 2|x ∩ g|`, so a witness `x` with `|x ∩ g| > |g|/2` is not of minimum weight.
This property is the **half-overlap rule**.
If `|x* ∩ g| = |g|/2`, then `x* + g` is another witness of minimum weight, which differs from `x*` only on the support of `g`.
If `x*` lacked the lowest-ranked variable `u` of `g`, then `x* + g` would hold it and agree with `x*` on every variable of lower rank, so `x* + g` would come first.
So in a tie, `x*` holds `u`.
Whether `|x* ∩ g|` is below `|g|/2` or equal to it, `2|x* ∩ (g \ {u})| ≤ |g| - 1`.
If `|g|` is odd, no tie can occur, and a stronger rule holds: `2|x ∩ g| ≤ |g|` gives `2|x ∩ g| ≤ |g| - 1` for every witness `x` of minimum weight, `u` included, as in Qubitserf ([references](#sec-references)).
The **load** of a support `S` on a known word `g` is `2|S ∩ g|` if `|g|` is odd, and `2|S ∩ (g \ {u})|` otherwise, and `S` **passes** the cut of `g` if its load is at most the **capacity** `|g| - 1`.
So `x*` passes every cut.
The search forbids each variable that would raise the load of the support on `g` above the capacity, until the load drops.
The load of a state is at most that of any witness that extends it, so no variable of `x*` is forbidden at a state `S ⊊ supp(x*)`.
The completeness argument of [The depth-first search](#sec-depth-first-search), applied to `x*`, therefore still holds.
Since the lowest-ranked variable of `x*` ranks no higher than that of any other witness of minimum weight, the argument of [Symmetries](#sec-symmetries) applies to it too.
Since `x*` is never cut along its path, its completion from each state `S ⊊ supp(x*)` on the path uses only available variables.
So the bounds and the forbidding of variables that are not viable, above, still keep the states on the path of `x*`.
The same argument applies to any lightest witness that passes every cut, and the search visits only supports that pass every cut.
So at any limit `W` at least the distance, the search finds a witness, though not necessarily a lightest one if `W` exceeds the distance.
At `W` equal to the distance, a root finds a witness exactly if it is the lowest-ranked variable of a lightest witness that passes every cut.
Below the distance, there is nothing to find.
A support within the limit has a load of at most `2W` on any word, so the search skips words with a capacity of at least `2W`.
Setting `stabilizer_overlap_cuts` of `SearchTuning` in `_tuning.py` to `False` turns these cuts off, and the search stays exact.
The argument above holds for the cuts of any subset of the known words, so the search also stays exact with only some of them.
The search leaves out the cuts of known words of weight at most one.

For a CSS code, the known words of the search for X-type logical operators are its X-type stabilizer generators, and those of a subsystem code its gauge generators.
The distance search of a classical code has no known words, since its `G` is empty, so the cuts change nothing there.
The search for the distance of a vector from a classical code (see "The distance of a vector from a classical code" in [Vectors with a given syndrome](#sec-syndromes)) excludes the rows of the generator matrix of the code, which are rows of `G`, so it cuts by them, and the argument above applies.
The half-overlap rule is a property of the minimum-weight vectors of a coset, and Qubitserf, QEDist, J. Y. Lee's public-regular-logical-frames, and tropidist prune by it ([references](#sec-references)).
With the cuts, the searches of surface, toric, and color codes, whose stabilizers are much lighter than their distances, visited about 4 to over 1000 times fewer states.

**Sums of pairs of checks.**
A distance search also adds sums of pairs of its checks as extra checks, and sums of pairs of its known words as extra known words, as Qubitserf and DistQLDPC do ([references](#sec-references)).
A sum of two checks is in `rowspan(H)`, so every word satisfies it: the words, the witnesses, and the supports with an empty syndrome stay the same.
The arguments above use only one property of an unsatisfied check: it holds an odd number of the variables of the support and an even number of those of any word, and so a variable of every completion.
In the problems of [Qubit codes that are not CSS](#sec-non-css), a sum of two checks likewise commutes with every word, so a symbol of every completion flips each unsatisfied sum.
So the completeness argument of [The depth-first search](#sec-depth-first-search), the bounds, and the forbidding of variables that are not viable hold with the sums among the checks, if `Δ` in `b1` counts the sums too.
A sum of two rows of `G` is in `rowspan(G)`, so the argument of the overlap cuts holds for it as a known word.
The symmetries, the logical test, and the weight divisor depend only on `ker(H)` and `rowspan(G)`, which do not change.

A sum of two checks helps the search if, when unsatisfied, it has fewer available variables than the unsatisfied checks or adds weight to the dual.
But every added check costs time at each state at which it is unsatisfied, and raises the overlaps that set the weights of the other checks.
The sums made the searches of quantum Tanner codes run 2 to 4 times faster.
So the search adds only sums that are not zero, differ from every check, and are no heavier than the heavier of their two checks, as Qubitserf and DistQLDPC do.
It takes them lightest first, until their total weight would exceed that of the checks, so that the checks have at most twice as many entries in all.
Without this cap on their total weight, the searches of codes with dense checks took up to about 7 times longer.
See `_connected_cluster/sparse_checks.py` for how the search finds the sums.
It chooses sums of known words in the same way, but sums only the known words no heavier than the heaviest check.
Known words can be dense, such as the rows of the generator matrix in the search for the distance of a vector from a classical code, above.
Finding the sums of dense words can cost far more than the search, and the cut of a word can forbid variables only at limits above about half its weight.
Setting `pair_sum_checks` of `SearchTuning` in `_tuning.py` to `False` turns the sums off, and the search stays exact.

Every pruning rule must also meet the thread requirements of [Correctness requirements](#sec-requirements), since threads search a costly weight limit by rebuilding each state from its path, and answer several syndrome queries of one search at once ([Threads](#sec-threads)).

<a name="sec-symmetries"></a>
### Symmetries

Let `Γ` be a group of column permutations that map `ker(H)` and `rowspan(G)` onto themselves, and so map witnesses to witnesses of the same weight.
For a ranking of the variables, the **root** of an orbit of `Γ` is its variable of lowest rank.
Take a witness `x` of minimum weight whose lowest-ranked variable `m` ranks lowest among all such witnesses.
If a variable `u` of the orbit of `m` ranked lower, an element of `Γ` that maps `m` to `u` would map `x` to a witness of minimum weight that holds `u`, contradicting the choice of `x`, so `m` is a root.
By the lemma, the completeness argument of [The depth-first search](#sec-depth-first-search) applies to `x` from `m`, so it suffices to search from the roots.
Since the lemma holds for every witness of minimum weight, the images of `x` included, `Γ` need not permute the rows of `H`.
qLDPC checks only that each generator maps `ker(H)` and `rowspan(G)` onto themselves, using `_information_sets/automorphism_families.py`, as the Brouwer-Zimmermann search (BZ, [brouwer_zimmermann.md](brouwer_zimmermann.md)) does.

qLDPC ranks the variables orbit by orbit, with the orbits in the order of their lowest indices, so that the search from each root forbids every earlier orbit.
A root forbids only variables of orbits whose roots rank lower, so for a given order of the orbits, no ranking forbids more.
Without symmetries, every variable is a root, ranked by its index.
Searching from one root per orbit follows Okada and Kasai, who take the orbits of cyclic shifts, and G. Lee (Appendix C.4), who takes them from automorphisms of the Tanner graph ([references](#sec-references)).
The generators of `Γ` are automorphisms that the caller of a distance function supplies on request, and the code classes supply the permutation automorphisms that they know, as the docstrings in `src/qldpc/codes/common.py` describe.

**When the search asks for automorphisms.**
Finding automorphisms, verifying them, and ordering their orbits can cost as much as visiting many states.
So the search of each sector asks for them at most once, before the first weight limit at whose end it predicts that it will have visited at least `automorphism_minimum_states` states (a field of `SearchTuning`) over all its limits.
It predicts the number of states that a limit visits from the counts of the last two limits, which are the same on any number of threads, as [Correctness requirements](#sec-requirements) requires.
The timing of the request does not change whether a limit finds a witness, since the argument above holds for any verified group, the trivial one included.
See the docstrings of `_connected_cluster/search.py` for how the search predicts, and the comment of `automorphism_minimum_states` in `_tuning.py` for when it asks before its first limit.

<a name="sec-search-to-distance"></a>
### Computing the distance from searches

**Logical test.**
A word is in `rowspan(G)` exactly if it is orthogonal to `ker(G)`, which holds the rows of `H`, so a word is a witness exactly if it has an odd product with a row of a basis of `ker(G)` modulo `rowspan(H)`.
The search packs the column of each variable in these rows into 64-bit blocks, and tests a state with an empty syndrome by XORing the blocks of its variables, which gives zero exactly for a word of `rowspan(G)`.

**Weight divisor.**
If the weight of every word is a multiple of a **weight divisor** `d`, the search tries only weight limits that are multiples of `d`.
For example, each block row of the checks of a pair-partition code sums to the all-ones vector, so its words have even weight.
The search infers `d` from a basis of `ker(H)` with `_information_sets/basis_families.py`, as BZ does.

**Exact distance.**
For each sector, the search keeps a lower bound `L` on the weights of its witnesses, starting at its divisor, and searches the sector with the lowest `L` at the weight limit `W = L`.
A witness found then is a lightest one over all sectors; otherwise every witness of the sector weighs more than `W`, and its `L` rises to the next multiple of its divisor.
The search ends once the lightest witness found weighs at most every `L`, and so needs no initial upper bound.
The sectors share the lightest witness found, as they do in BZ, and an upper bound that the caller passes, such as a known distance of another sector, acts as a witness of that weight.
A `cutoff` above the `L` of a sector makes its first limit the largest multiple of its divisor at most `cutoff`, and a witness within that limit is returned at once, though it can be heavier than the distance.

**Termination.**
Each limit ends, since the search from a root is a finite tree of depth at most `W`.
A sector without witnesses is not searched.
The lightest witness of any other sector, with `n` variables and divisor `d`, weighs a multiple of `d` that is at most `n`, so the sector takes at most `n // d` limits.
A search that needs more limits than the sum of these over its sectors has a bug, and raises a `RuntimeError` rather than looping forever.

**Interrupts.**
A keyboard interrupt cannot stop a compiled call, and takes effect only after the call returns, as a `KeyboardInterrupt` or as a `SystemError` that the interrupt caused.
So a distance search runs each weight limit in chunks: compiled calls that each count at most `2**search_chunk_exponent` states, where `search_chunk_exponent` is a field of `SearchTuning`, and that can stop and resume without changing the result, as [Threads](#sec-threads) shows.
The passes that choose the work items of threads ([Threads](#sec-threads)), and each syndrome query ([Vectors with a given syndrome](#sec-syndromes)), are single compiled calls without a limit on their states, so an interrupt waits for them.

<a name="sec-non-css"></a>
### Qubit codes that are not CSS

A Pauli operator on `n` qubits, up to a phase, is a vector `(a | b)` of `2n` bits, which acts on qubit `j` as `X` if `(a_j, b_j) = (1, 0)`, as `Z` if it is `(0, 1)`, and as `Y` if it is `(1, 1)`.
Two operators commute if their symplectic product vanishes, and the weight of an operator is the number of qubits on which it is not the identity.
For a qubit code, `H` holds the stabilizers, the words are the operators that commute with them, and `G` holds the gauge generators, which are the stabilizers for a stabilizer code.

Each qubit is a variable whose nonzero **values** are `X`, `Z`, and `Y`, and a **symbol** is a variable with one of its values.
A set of symbols on distinct variables stands for the operator with those values there, and a symbol **flips** a check that anticommutes with it on its qubit.
The Tanner graph joins each check to the symbols that flip it.
In the binary problems ([The distance problem](#sec-problem)), symbols are variables, each with one value.
The sections from [Minimum-weight witnesses are connected](#sec-connectivity) through [Computing the distance from searches](#sec-search-to-distance) carry over with symbols for variables:

- **Lemma.**
  The components of a support are those of the graph that joins each check to the qubits on which it acts.
  A check meets at most one component, so it commutes with the restriction of `x` to each, and the rest of the proof only sums restrictions.
  A symbol flips only checks that act on its qubit, so the search grows supports that are connected in this graph.
- **Search.**
  A state is a set `S` of symbols on distinct variables, with a set `F` of forbidden symbols, and the available symbols of an unsatisfied check `c` are those that flip `c`, are not in `F`, and lie on variables outside `S`.
  While the search is in the subtree of a child, it blocks the other values of the variable of the child, since an operator has one value on each qubit.
  The symbol of a child joins `F` for its later siblings, but the other values of its variable do not, since a later sibling can lead to a witness with another value there.
  The search from a root starts from the empty state, whose children are the three symbols of the root.
- **Completeness.**
  For a state whose `S` holds only symbols of `x` and whose `F` holds none, each unsatisfied check `c` anticommutes with the restriction of `x` to the variables of `S` and commutes with `x`, so a symbol of `x` on another variable flips `c`.
  The first such symbol among the children of `c` is visited before it joins `F`, and earlier siblings block their other values only within their own subtrees.
- **Pruning.**
  A completion has one symbol on each new variable, and the overlaps, weights, and repairs of [Pruning](#sec-pruning) are those of symbols.
  A `Y` flips the checks that act on its qubit as `X` or `Z`, an `X` those that act as `Z` or `Y`, and a `Z` those that act as `X` or `Y`.
- **Overlaps with known words.**
  The known words are the gauge generators, the stabilizers of a stabilizer code.
  If `x` and a known word `g` have equal values on `a` qubits and different nonzero values on `b` qubits, then `wt(x + g) = wt(x) + |g| - 2a - b`, so the argument of [Pruning](#sec-pruning) gives `2a + b ≤ |g|` for a witness of minimum weight, and `2a + b ≤ |g| - 1` for the canonical one, with `a` and `b` counted without the lowest-ranked qubit `u` of `g`.
  The canonical witness is chosen by comparing supports, as before.
  So a symbol on a qubit of `g` other than `u` adds 2 to the load of `g` if it has the value of `g` there and 1 otherwise, and the capacity is again `|g| - 1`.
  Several witnesses of minimum weight can share the least support with different values; any of them serves as the canonical one, since the argument compares only supports.
  The rule for words of odd weight does not carry over, since `2a + b` can be odd: it applies only in binary problems, in which every symbol adds 2.
- **Symmetries.**
  A permutation of the qubits moves both halves of each vector, and qLDPC verifies it on all `2n` columns; the roots and ranks are those of variables, and the search from a root forbids every value of the variables of lower rank.
- **Logical test and divisor.**
  The test block of a `Y` is the sum of those of `X` and `Z`, and qLDPC gives these problems no weight divisor, so their limits step by one.

Lee et al. extend the branch and bound to stabilizer codes that are not CSS (Appendix B.2), as this section does ([references](#sec-references)).

<a name="sec-syndromes"></a>
### Vectors with a given syndrome

For a nonzero syndrome `σ`, the solutions of `Hx = σ`, if any, form a coset of `ker(H)`.
A **syndrome query** asks for a solution of weight at most `W`.
If `H` holds the stabilizers of a stabilizer state, a lightest solution is a coset leader, a lightest Pauli error with syndrome `σ`.
For a code with logical qubits, the query ranges over every logical class, and does not use `G` to decide which vectors count.
The query searches as [The depth-first search](#sec-depth-first-search) does, but from the empty support, without roots, and with ranks only in its overlap cuts (below): the syndrome of a state is `σ + Hx_S`, where `x_S` is the vector with support `S`, and the search reports `S` once that syndrome is empty.

**Completeness.**
Let `x` be a lightest solution, and take a state with `S ⊊ supp(x)` and `F ∩ supp(x) = ∅`, such as the empty state.
The syndrome of the state is that of the restriction of `x` to `supp(x) \ S`, which is not empty, or else `x_S` would be a lighter solution, so the argument of [The depth-first search](#sec-depth-first-search) carries over.
The pruning ([Pruning](#sec-pruning)) also carries over, with completions that empty the syndrome, as does the handling of the values `X`, `Z`, and `Y` ([Qubit codes that are not CSS](#sec-non-css)).
The support of `x` need not be connected, but the restriction of `x` to each component flips a check of `σ`, through which the search can enter that component.

**Overlaps with known words.**
For any word `g` of `ker(H)`, `x + g` has the same syndrome as `x`, so the cuts of [Pruning](#sec-pruning) apply with known words of `ker(H)`, and a lightest solution whose support comes first, the canonical one, passes every cut.
Supports are ordered by the search's current ranks, which follow the indices unless symmetries of an earlier distance search set them; the argument holds for any fixed order of the variables.
This is the classical property that a coset leader meets each word of the code in at most half of that word.
A query uses as known words the rows of `G` and the words of `ker(H)` that the caller of the search adds for its queries.
A query for the lightest errors on a stabilizer state can use its stabilizers as known words: they commute with each other, so they lie in `ker(H)`, which they span if the state is pure.
Distance searches do not use the added words: for a word `g` outside `rowspan(G)`, `x + g` need not be a witness, so the cut of `g` can forbid every lightest witness.
The cuts can change which solution a query returns, but not whether the query finds one within a limit, so the answers and lower bounds of the queries do not change.

**Sums of pairs of checks.**
The sums of checks of [Pruning](#sec-pruning) carry over to queries: every vector of `ker(H)` satisfies a sum of two checks, so the completeness argument above holds with it among the checks, and its syndrome bit is the sum of those of its two checks, which a query adds to its syndrome.
So with `pair_sum_checks`, the syndrome queries of `_connected_cluster/search.py` add them too, but not the sums of known words, which only distance searches use.
The coset searches of `CosetLeaderSearch` (below) add no sums.
On stabilizer states of the gross code, the [[144,12,12]] bivariate bicycle code, the sparser checks of these searches have light sums, and the sums made batches of queries take 3 to 4.5 times as long.

The roots, the forbidding of variables of lower rank than the root, the symmetries, the weight divisor, and the logical test of a distance search do not carry over: the nonzero syndrome gives the empty state a check to branch on, a syndrome is not invariant under the symmetries of the code, the weights of the solutions need not share a divisor, and every solution counts.

**Coset searches.**
`CosetLeaderSearch` of `coset_leaders.py`, built with `method="connected_cluster"`, answers its queries by the syndrome queries of one or two coset searches of `_connected_cluster/coset.py` (two for the CSS weight; see [problems.md](problems.md#sec-coset-leader-search) for how).
Threads can run the queries of one coset search at once ([Threads](#sec-threads)), so a query only reads its coset search ([Correctness requirements](#sec-requirements)).
A coset search and its syndrome queries make three choices, none of which changes whether a query finds a solution within a limit, or the bounds that it proves:

- **Sparser checks.**
  Its checks can be dense, such as row-reduced stabilizers, so it replaces them with sparser checks of the same span, and maps the syndrome of each query to them.
  A lightest basis of the span would need an exact search for each of its rows, so `_connected_cluster/sparse_checks.py` instead takes candidates from row reductions in random orders of the columns, and keeps a lightest basis of the candidates and the current checks, in rounds that `max_coset_sparsifying_rounds` and `sparsifying_rounds_without_improvement` limit.
  Checks with the same span give the same answers and bounds, so the rounds and their random column orders (reproducible with a fixed seed) change only the speed of the queries and which errors they return.
- **Increasing limits.**
  The batch queries of `_connected_cluster/coset.py` try the limits from 2 (or from a larger floor that the caller gives) up to `W` in turn, and stop at the first limit within which they find a solution.
  That solution is a lightest one unless it is within the floor; see [problems.md](problems.md#sec-coset-leader-search) for how `CosetLeaderSearch` sets floors.
  So `CosetLeaderSearch.get_min_weights` returns minimum weights, and a change must keep this order.
  A query at limit `W` alone can wander through many heavy supports before it reaches a much lighter solution.
  So the order also speeds up `CosetLeaderSearch.find_first_not_within_max_weight` when most syndromes of a batch have a solution within `W`, as in the batches of `certify_bounded_fault_propagation`.
  A single query, `CosetLeaderSearch.get_min_weight_bound`, needs no lightest solution, and searches at `W` directly, since a caller may raise `W` one step at a time.
- **Memos of overlaps.**
  The checks of a syndrome query can stay dense, so a symbol can flip many unsatisfied checks.
  A state that does not compute the overlaps of all symbols in one pass (see `_connected_cluster/search.py` for when this happens) would compute the overlap ([Pruning](#sec-pruning)) of a symbol once for each unsatisfied check that the symbol flips.
  So a query memoizes the overlap of each symbol within a state.
  A distance search, whose checks are usually sparse, does not, since the bookkeeping would cost more than it saves.
  `_connected_cluster/search.py` makes this choice.
  A memo serves only the state that computed it ([Correctness requirements](#sec-requirements)).

A coset search first finds the solutions of weight at most one, and searches only the syndromes that have no such solution, whose solutions therefore all have weight at least two.
A single query looks up its syndrome in a table of the syndromes of the vectors of weight at most one.
A batch query maps its syndrome to the sparser checks, then compares it with the checks flipped by each symbol of the first check in the syndrome, since a single symbol with this syndrome must flip that check.
A search at limit `W` that finds no solution proves that every solution is heavier than `W`.
These facts give the lower bounds of the answers, which the docstrings of `_connected_cluster/coset.py` state for each kind of query.

**The distance of a vector from a classical code.**
The vectors with a given syndrome form a coset, whose least weight can also come from a distance search rather than a syndrome query.
`ClassicalCode.get_distance_exact(vector=v)` finds the least weight of `v + c` over the words `c` of a classical code with checks `H` and generator matrix `G_C`, the weight of the coset of `v`.
With the connected-cluster method, it runs a distance search with one more bit `b`, the checks `[H | Hv]`, and the excluded rows `[G_C | 0]`.
A vector `(x, b)` satisfies these checks exactly when `Hx = b Hv`.
So with `b = 1`, `x` is in the coset of `v`, and with `b = 0`, `x` is a word of the code, which the excluded rows span.
The witnesses of the search are therefore the vectors of the coset with `b = 1` appended, and each weighs one more than its vector: the coset weighs one less than the distance of the search, and a cutoff of the coset weight is a cutoff one higher in the search.
`v` itself is in its coset, so the coset weighs at most `wt(v)`.
If `wt(v)` is at most the cutoff, the weight `wt(v)` is returned without a search.
Otherwise the search is limited to weight `wt(v)`, and a search that finds no witness within it shows that the coset weighs `wt(v)`.

<a name="sec-sparser-stabilizers"></a>
### Sparser stabilizers of subsystem codes

The distance search of a subsystem code needs checks whose row space is its stabilizer group ([The distance problem](#sec-problem)).
`get_distance_css` and `get_distance_pauli` derive a basis of that group, the **derived basis**, from the gauge generators by row reduction; it can be much heavier than the lightest generators of the group.
For example, take the rotated toric code on 256 qubits with one logical qubit made a gauge qubit.
Its plaquettes, of weight 4, generate the stabilizer group, but the derived basis has rows of weight up to about ten times the weight of a plaquette.
So whenever these functions run a connected-cluster search, they give it two sets of checks (see `distances.py`).
The second set is the derived basis, made sparser as for coset searches ([Vectors with a given syndrome](#sec-syndromes)) in up to `max_distance_sparsifying_rounds` rounds.
The first set is the gauge generators that are stabilizers, except any that are heavier than every row of the second set.
Together, the two sets span exactly the stabilizer group, since the second spans it and the first lies in it; so they have the same kernel as the derived basis, the answers do not change, and the automorphisms of the code apply as before ([Symmetries](#sec-symmetries)).
A distance search needs only the span of its checks, and no map of syndromes, so it can keep redundant checks.
These can strengthen it, since each unsatisfied check can prune a state or offer fewer branches.

<a name="sec-threads"></a>
### Threads

A costly weight limit of a distance search runs on `num_threads` threads of `SearchTuning`, which share the read-only tables of the search.
The overlap cuts ([Pruning](#sec-pruning)) are among these tables: a distance search tabulates them at the start of its first weight limit, and again at the start of the limit at which symmetries change the ranks ([Symmetries](#sec-symmetries)), each time before the threads of that limit start.
The threads give the same witness and count of states as a search on one thread, so that the decisions that depend on them, such as when to ask for symmetries ([Symmetries](#sec-symmetries)), the growth of the states, and the switch of `method="auto"` (the module docstring of [`_auto.py`](_auto.py)), do not depend on the number of threads.

**Work items.**
The **frontier** at depth `D` is the set of the states with `D` symbols that the search enters, and the frontier at depth 0 is the set of roots.
A **work item** is a state of the frontier with its subtree, and is named by its root and by the branch, counting from zero, that each state on its path takes.
In DFS order, the items partition the states of at least `D` symbols, and the other states are **above** the frontier.

**Replay.**
A thread searches an item by replaying its path from the root: at each state of the path, it marks the earlier siblings of the next state as tried, and takes the next state.
What the search has forbidden, blocked, and loaded at a state depends only on the state's path, its earlier siblings, and the forbidden symbols of the root, since the search undoes what a state forbade, blocked, and loaded on the overlap cuts ([Pruning](#sec-pruning) and [Qubit codes that are not CSS](#sec-non-css)) when it leaves the state.
Once the search leaves the subtree of an earlier sibling, the sibling's net effect is only that its symbol stays tried, even if the bound `b1` skipped its state.
So the replay rebuilds the forbidden and blocked symbols, including those that are not viable, and the loads, exactly as one thread has them.
The thread then searches the subtree of the item as one thread does, until it goes back above the frontier.

**Stopping and resuming in chunks.**
On each entry, including during replay, a state with a nonempty syndrome chooses its branches before following the path or stopping.
This includes the empty support of a syndrome query, so the compiled search needs only one copy of the branch selection code.
A distance root starts instead with the available values of its variable, and a nonempty support with zero syndrome needs no branches.
A compiled call of the search stops once it has counted a chunk of states (states that a replay enters do not count), just before a state takes its next branch.
So it returns to Python often, whether it runs on one thread or on several ([Computing the distance from searches](#sec-search-to-distance)).
It returns its stack as a path: the branch that each state on it takes, and the next branch of its last state.
It also returns, for each state of the path, its **end**: the first branch that the search does not take from the state.
This is the state's number of branches, unless the state lies on the item's path above the frontier, in which case its end is one past its branch on that path.
The next call replays that path with those ends, as it would the path of an item, counts none of the states that the replay enters, and resumes from the next branch.
By the replay argument, the calls of a limit together visit and count the same states as a single call would, and find the same witness.

**Choosing the frontier.**
The calling thread deepens the frontier from the roots, one depth at a time, until it has about one item for each chunk of states that it predicts ([Symmetries](#sec-symmetries)) the limit will visit.
`_connected_cluster/search.py` bounds this target so that each thread gets enough items and the deepening stays cheap.
Each pass of the deepening replays the current items, enters their states, which are then above the frontier, and lists their children rather than entering them.
A pass that enters a witness ends the deepening, and every item that it lists comes before that witness in DFS order.
The frontier changes only how the threads share the work: the items partition the states below it, and the ordered commit, below, counts each state above it once.

**Claiming work items.**
The threads claim the items one at a time, in DFS order, through `_threads.py`.
The subtrees of the roots shrink quickly in the order of their ranks, so the work of one item can differ from that of the next by orders of magnitude.
Claiming one item at a time shares both this uneven work and the items before the first witness among the threads.
The claims change only which thread searches an item, not the result.

**Ordered commit.**
A thread searches each item that it claims in chunks.
When a thread finds a witness, the earlier items must still finish: one of them may contain an earlier witness in DFS order.
The scheduler in `_threads.py` skips later items that have not started and stops any running later item after its current chunk.
The search returns the witness of the first item that has one, or else the witness found while deepening the frontier, if any.

The state count matches that of a single thread.
If the returned witness was found in an item, the count includes the states above the frontier that precede the witness in DFS order, all states in earlier items, and the states in that item through the witness.
If the returned witness was found while deepening the frontier, the count includes the states above the frontier through the witness and every state in the work items, which all precede it.
Without a witness, the search counts every state.

**When to split.**
A limit runs on threads only if `num_threads` of `SearchTuning` exceeds one and the search predicts that the limit visits enough states to repay the cost of splitting it, a threshold that `connected_cluster_split_shift` sets.
A first limit at the weight divisor is predicted to visit no states, so it runs on one thread.
A first limit that a `cutoff` sets above the divisor has no prediction; see `_connected_cluster/search.py` for when it splits.
The threshold changes only the speed of the search, since the threads give the results of one thread.

**Syndrome queries.**
A syndrome query ([Vectors with a given syndrome](#sec-syndromes)) runs on one thread.
The batch queries of `CosetLeaderSearch` instead move the rest of a costly batch to threads in blocks of syndromes, each answered by one compiled call, and give the same answers as one thread (see the docstring of `CosetLeaderSearch`).
See the comment of `search_chunk_exponent` in `_tuning.py` for when a batch moves, and in which units its queries count their work.
A coset search tabulates the overlap cuts of its queries when it is built or given words, so the threads of a batch only read the search.

<a name="sec-requirements"></a>
## Correctness requirements

Changes to the search can use other bounds and orders, but must meet these requirements.

- **Prune only by bounds that hold for every witness that extends the state** ([Pruning](#sec-pruning)).
  A bound must be a lower bound on the number of variables that such a witness adds, all of which are available ([The depth-first search](#sec-depth-first-search)).
  A bound that is too strong can still give the right distance, so the tests need cases where the bound is tight at the distance, such as the tests of known distances.
- **Forbid a variable for a subtree as not viable only if no completion of the state within the weight limit holds it**, and make it available again when the search leaves the state.
- **Forbid a symbol by an overlap cut at a state only if the canonical witness, or canonical solution, does not extend the state or lacks the symbol** ([Pruning](#sec-pruning)).
  The cut of each known word leaves out its lowest-ranked variable under the search's current ranks, except that a binary word of odd weight in a binary problem keeps every variable in its support.
  Syndrome queries use the same ranks.
  The loads of the overlap cuts are undone when a symbol leaves the support.
  The canonical witness has a support that comes first in the order of these ranks, with ties in values broken arbitrarily.
  A distance search may use only words of `rowspan(G)` as known words, while a syndrome query may use any word of `ker(H)` ([Vectors with a given syndrome](#sec-syndromes)).
  A cut that ignored the ranks that symmetries set could forbid the only witness that the roots reach, so the tests check that each root finds exactly the lightest witnesses that pass every cut, with and without symmetries.
- **Add only checks in the span of the checks, and only known words in `rowspan(G)` for a distance search or in `ker(H)` for a syndrome query** ([Pruning](#sec-pruning) and [Vectors with a given syndrome](#sec-syndromes)), map the syndrome of a query to the added checks, and count the added checks in `Δ`.
  A sum of a check and a vector outside the span would cut witnesses, and too small a `Δ` would make `b1` prune states that a witness extends.
- **Give the same exact distances, and the same answers and lower bounds of coset queries, with `restrict_viable_symbols` and `stabilizer_overlap_cuts` on and off** ([Pruning](#sec-pruning)), so the tests compare these settings with enumeration.
- **Give the same exact distances, and answers of the syndrome queries of `_connected_cluster/search.py`, with `pair_sum_checks` on and off** ([Pruning](#sec-pruning)), so the tests compare this setting with enumeration.
- **Give each variable at most one value**: block the other values of the variable of a symbol while the symbol is in the support, unblock them when the search leaves its branch, and let a sibling forbid only its own symbol.
  Without the blocking, distances would not change, but a witness could hold two symbols on one variable and overstate its weight, so the tests check witnesses at every weight limit.
- **Forbid each earlier sibling's symbol, and every value of the variables of lower rank than the root.**
  Without this, the results would not change, but the search would be slower, so the tests compare the number of states that a search visits with a count by hand.
- **Verify the automorphisms, and make each root the lowest-ranked variable of its orbit under all generators**, since roots from unverified permutations are unsound.
- **Preserve the logical test**: a state with an empty syndrome holds a witness exactly if its product with some test row is odd, and no word of `rowspan(G)` may be reported.
- **Use a proven weight divisor**, since a divisor that does not divide the weight of some witness would skip that weight.
- **Start a syndrome query from its syndrome alone**, without roots, symmetries, divisor, or logical test, and with ranks only in its overlap cuts ([Vectors with a given syndrome](#sec-syndromes)).
  The search keeps only the distinct nonzero checks, so the syndrome of the given checks must be mapped onto them, and a syndrome with a nonzero entry for a zero check, or with different entries for two equal checks, has no solution.
- **Reuse an overlap or a repair only within the state that computed it**, since another state can have another syndrome or other weights.
  Compute a repair only after weighing all the unsatisfied checks, since it sums their weights.
- **Give coset queries only proven lower bounds**: a bound of 2 needs the syndrome to have no solution of weight at most 1, which the table of these vectors or the comparison with the checks of symbols shows, and a bound above a limit needs a complete search at that limit ([Vectors with a given syndrome](#sec-syndromes)).
  A caller that raises its limit to each bound would silently get wrong weights from a bound above the minimum, so the tests compare the exact bounds with brute force.
- **Try the weight limits of a batch query of a coset search in increasing order, from 2 or the caller's floor** ([Vectors with a given syndrome](#sec-syndromes)), so that the first solution found is a lightest one unless it is within the floor, as `CosetLeaderSearch.get_min_weights` requires; the tests compare these weights with exhaustive minima.
- **Keep the span of the checks of a coset query**, with an invertible map of the syndromes to the sparser checks, or the queries would search other cosets.
- **Keep the span of the stabilizers of a subsystem code exactly** ([Sparser stabilizers of subsystem codes](#sec-sparser-stabilizers)): a smaller span would admit words that anticommute with a stabilizer, and a larger one would miss dressed logical operators; redundant rows need no map.
- **On threads, give the same witness and count of states as a search on one thread, and give the batches of `CosetLeaderSearch` the answers of one thread, including the first index of a syndrome without an error within `max_weight`** ([Threads](#sec-threads)): replay the path of each work item and of each chunk exactly, count no state that a replay enters, run every item before the first with a witness in full, and count the states above the frontier once.
  The decisions that depend on these counts would otherwise depend on the number of threads.
  So decisions must read only a limit's witness and count of states, and nothing else that the limit leaves, since on threads the items after the first witness may or may not have run.
  The tests of the rules on threads in this bullet and its sub-bullets cite [`connected_cluster.md#sec-requirements`](#sec-requirements).
  - **Make what the search has forbidden, blocked, and loaded at a state depend only on the state's path and earlier siblings, so that replay rebuilds it** ([Threads](#sec-threads)).
    A pruning rule may keep per-state data only if leaving the state undoes it, as the forbidding and blocking of symbols and the loads of the overlap cuts are undone, and may add checks and known words only as tables built before the search, as the light sums of pairs of checks are ([Pruning](#sec-pruning)).
    It must not carry memos, learned constraints, or sets of states already seen from one state or root to another, and must keep the depth-first order of the search.
    A change that breaks this, such as a best-first search, needs its own way to split a limit across threads ([Threads](#sec-threads)).
  - **Make the compiled search of `_connected_cluster/search.py` and the compiled batch loop of `_connected_cluster/coset.py` write only to arrays that they allocate**, and the loop also to the weights of its own rows, but never to the tables of the search, since threads run them without the global interpreter lock.
    A test of `_connected_cluster/search_test.py` runs weight limits on threads with every array of their search, such as its tables, read-only, and gives each call of the compiled search on threads read-only views of its other arrays, such as the roots and paths of work items and the paths and ends of chunks, so that numba rejects a write to one in any branch of compiled code.
    A test of `coset_leaders_test.py` does the same for batches of coset queries, whose batch loop gets read-only views of every array but the weights that it writes.
    Both check that the arrays are unchanged.
    Review checks the writes that these tests miss, such as those through `.flat`, `np.ascontiguousarray`, `np.asfortranarray`, `np.nditer`, or `np.fill_diagonal`, which numba compiles anyway; those on paths that the tests do not run with the arrays read-only; and, in plain Python, those that tests do not run.
  - **Write shared results only in a thread's own entries, or under a lock.**
    The other code that threads run writes only its own entries of shared results, such as the counts of states of its items, the weights of its rows, and the witness of an item or the bound of a row that ends the work, which it records under its own key.
    `_threads.py` keeps the first item that ends the work under a lock, whether the items are the work items of a distance search or the blocks of a batch of coset queries.
    Review checks this.
  - **Call no numba-parallel code on threads, and read the tuning there only from the search.**
    The [code standard](../../../../docs/source/contributing/standards/code.rst#code-organization) states these rules for the whole package, and the docstring of [_thread_rules_test.py](_thread_rules_test.py) says which tests check them.
    The docstrings of [_threads.py](_threads.py) say why the rules hold.
    Review checks both rules on paths that tests do not run on threads.
  - **Build the tables of the overlap cuts on the calling thread before a limit splits or a batch of coset queries runs**, so that threads and queries only read them.
    Tabulate them again when symmetries change the ranks ([Threads](#sec-threads)).
- **Return the exact minimum unless a cutoff permits an early exit**: the limits rise one divisor at a time, so that the first witness is a lightest one, and an early exit returns the weight of a known witness, an upper bound.

<a name="sec-references"></a>
## References

- I. Dumer, A. A. Kovalev, and L. P. Pryadko, "Distance verification for classical and quantum LDPC codes", IEEE Transactions on Information Theory 63, 4675 (2017), [arXiv:1611.07164v1](https://arxiv.org/abs/1611.07164v1): the irreducible-cluster technique, and Lemma 3.
- A. A. Kovalev, I. Dumer, and L. P. Pryadko, "Linked-cluster technique for finding the distance of a quantum LDPC code", Information Theory and Applications Workshop, 2013, pp. 1–6, [arXiv:1302.1845v1](https://arxiv.org/abs/1302.1845v1): Theorem 1.
- I. Dumer, A. A. Kovalev, and L. P. Pryadko, "Numerical techniques for finding the distances of quantum codes", IEEE International Symposium on Information Theory, 2014, pp. 1086–1090, [arXiv:1405.0348v1](https://arxiv.org/abs/1405.0348v1): the technique driven by unsatisfied checks.
- I. Dumer, A. A. Kovalev, and L. P. Pryadko, "Thresholds for correcting errors, erasures, and faulty syndrome measurements in degenerate quantum codes", Physical Review Letters 115, 050502 (2015), [arXiv:1412.6172v1](https://arxiv.org/abs/1412.6172v1): irreducible Pauli operators.
- K. Okada and K. Kasai, "Pair-partition constructions for CPM-based quantum LDPC codes", Section V, [arXiv:2607.14091v4](https://arxiv.org/abs/2607.14091v4): the branch and bound, the bound `b1`, roots from cyclic shifts, and Lemma 2, with the implementation in [kasaikenta/pair-partition-cpm-css-codes](https://github.com/kasaikenta/pair-partition-cpm-css-codes).
- J. Y. Lee, K. Okada, N. Maskara, K. Kasai, and H. Zhou, "Design principles for ultra-high-rate quantum codes", [arXiv:2609.30069v1](https://arxiv.org/abs/2609.30069v1): the pair-partition codes, and the branch and bound in Appendix B, for codes that are not CSS in Appendix B.2.
- G. Lee, "Bicycle race: small two-block codes on the Pareto frontier", Appendix C.4, [arXiv:2610.13880v2](https://arxiv.org/abs/2610.13880v2): roots from the automorphisms of the Tanner graph.
- [QEC-pages/dist-m4ri](https://github.com/QEC-pages/dist-m4ri/tree/4cc9c126e314d1e36bdefbb5e68b77c274e3065e), by L. P. Pryadko and W. Zeng, at commit `4cc9c12`: its option `cc_prune=2` prunes by the fractional cover bound of [Pruning](#sec-pruning), which Lemma 7 ("admissible bounds"), part (e), of its [`doc/cc_completeness.tex`](https://github.com/QEC-pages/dist-m4ri/blob/4cc9c126e314d1e36bdefbb5e68b77c274e3065e/doc/cc_completeness.tex) proves.
- H. Crowder, E. L. Johnson, and M. W. Padberg, "Solving large-scale zero-one linear programming problems", Operations Research 31, 803 (1983), and Section 4.3 of its preprint, INRIA report RR-0089 (1981), [inria-00076472v1](https://inria.hal.science/inria-00076472v1): reduced-cost fixing.
- P. M. F. Yamagishi, M. Fampa, and J. Lee, "The dual-path fixing strategy and its application to the set-covering problem", Section 3.1, Theorem 3, and the remark after it, [arXiv:2601.20977v2](https://arxiv.org/abs/2601.20977v2): reduced-cost fixing for set covering, and its validity with any feasible dual solution.
- [Quantinuum/Qubitserf](https://github.com/Quantinuum/Qubitserf/blob/04b9349a2d421815c35b2a3d53878167e7237f47/cpp/distfind/cc.cpp), `cpp/distfind/cc.cpp`, lines 251–288 and 421–431 at commit `04b9349`: cuts by the overlaps with stabilizers, leaving out the first qubit of each stabilizer of even weight; and lines 182–213 and 217–219: sums of pairs of checks, and of pairs of stabilizers, no heavier than the heavier of each pair, added as checks and known words.
- [guluchen/DistQLDPC](https://github.com/guluchen/DistQLDPC/blob/fae495bce77d6fff2cbb308aaca0676b45c8e98e/src/cc/cc_half.h), `src/cc/cc_half.h`, lines 139–160 at commit `fae495b`: sums of pairs of checks, and of pairs of stabilizers, no heavier than the heavier of each pair, as redundant checks and known words.
- [yeon-lee/QEDist](https://github.com/yeon-lee/QEDist/blob/71a0f0c1020ffa48f6839e15c1a24b6642a8480e/cssdist/native_css/exact.cpp), `cssdist/native_css/exact.cpp`, lines 136–138 and 222 at commit `71a0f0c`, and J. Y. Lee, "Designing group-valued codes with full regular low-weight bases", [arXiv:2610.06820v1](https://arxiv.org/abs/2610.06820v1), with [yeon-lee/public-regular-logical-frames](https://github.com/yeon-lee/public-regular-logical-frames/blob/04ad4795ad15cb89ee47b7868ff925c30b2fc731/src/lp_exclusion.cpp), `src/lp_exclusion.cpp`, lines 68–69 at commit `04ad479`: pruning of supports that meet a stabilizer in more than half of it.
- [Fanerst/tropidist](https://github.com/Fanerst/tropidist/blob/b03ec2d4077f287f89f97b5c2c16ce5ce17c2c58/cdist/gmitm.c), `cdist/gmitm.c`, lines 388–416 at commit `b03ec2d`, the program of Cheng, Guo, and Pan, [arXiv:2611.08247v1](https://arxiv.org/abs/2611.08247v1): the half-overlap rule of [Pruning](#sec-pruning), as "kernel dominance", by sets of variables with zero syndrome and zero logical value (see lines 207–210 for the name).
