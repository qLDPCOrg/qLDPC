# Brouwer-Zimmermann distance search in qLDPC: the source code and its requirements

<a name="sec-scope"></a>
## Purpose and scope

This guide is for contributors about to change how qLDPC runs its Brouwer-Zimmermann searches, estimates their work, or uses heuristics to decide how much work they do.
It describes how the searches run and estimate their work, maps their heuristics, and lists the correctness requirements that a change must meet.
It takes as given the bounds of the algorithm, which [brouwer_zimmermann.md](brouwer_zimmermann.md) proves, and leaves the step-by-step procedures of the heuristics to the docstrings of their modules.
It uses the [terms of the package README](README.md#sec-terms), and, like code comments, calls a search basis a **set** for short.

<a name="sec-coset-searches"></a>
## Coset searches

`CosetLeaderSearch` of [coset_leaders.py](coset_leaders.py) applies the Brouwer-Zimmermann (BZ) search to cosets `u + V`, unless it is built with `method="connected_cluster"`.
A query of `CosetLeaderSearch` asks whether the coset of a syndrome has a word within a maximum weight, and runs one or two **coset searches**.
They are a search of Pauli errors or, for the CSS weight `max(|x|, |z|)` on a CSS state, searches of the X and Z parts of the errors, each in a coset of a classical code ([problems.md](problems.md#sec-coset-leader-search)).

In a coset search, each family of search bases is packed with its full rows, and with the certificate of its ranks and maximum coverage ([Families for coset searches](brouwer_zimmermann.md#sec-coset-families)).
That certificate uses no weight divisor, even when the disjoint packing described in [Heuristics and cost models](#sec-heuristics) infers one for `V`, since the words of a coset need not share it ([Rounding the certificate to a proven weight multiple](brouwer_zimmermann.md#sec-weight-multiples)).
If `V` is even, a search can round its bounds up to the parity of a coset.
It does so when some coset is odd, which holds exactly when some word whose syndrome has one set bit is odd.
In a search of Pauli errors, an error weighs at least half the Hamming weight of its binary word, so the search has the **weight factor** `η = 2`: after any rounding to parity, it divides its bounds by `η`, rounding up.
A search of X or Z parts has `η = 1`.

A **search by Hamming weight** weighs each binary word that it scans by its Hamming weight divided by `η`:

- A search of Pauli errors by physical weight is a search by Hamming weight, since it scans the images of the errors under the map `T` of [Pauli weight as Hamming weight](brouwer_zimmermann.md#sec-pauli-weight), and the image of an error has twice its physical weight.
- The searches of X parts and of Z parts, into which `CosetLeaderSearch` splits a query by CSS weight on a CSS stabilizer state, are searches by Hamming weight too.
- A search of Pauli errors by CSS weight, on a stabilizer state that is not CSS, weighs an error by `max(|x|, |z|)`, so it is not a search by Hamming weight.

Only coset searches by Hamming weight can weigh words by their tails and skip completions by completion tables, on the routes by tails described below.

A query starts from the **word of its syndrome**, the sum, over the set bits of its syndrome, of the words with unit syndromes ([_cosets.py](_cosets.py)).
It reduces that word to the offset of a search basis only when it first reaches the basis, since many queries end at an early search basis of layer zero.
It stops at its **stopping step**, the first step whose bound exceeds the maximum weight, unless it finds a light enough word sooner.
[_information_sets/certificates.py](_information_sets/certificates.py) finds stopping steps by a binary search over the steps, whose bounds never decrease, and also adds up the work of the steps ([Work estimates](#sec-work-estimates)).

Each family of a coset search keeps the bounds of its steps in a **planning buffer**: one table for each coset parity if the search rounds to parity, and a single table otherwise; a query uses the table for its coset's parity.
Each table has an extra row that caches one stopping step.
For a nonnegative maximum weight, a query reuses the cached step if that step is also the stopping step for that maximum weight, and otherwise finds the step and caches it.
A cache keeps the coset searches, so callers share them and the planning buffers of their families.
The batch loops of coset searches run without the global interpreter lock ([Behavior that spans modules](#sec-cross-file-behavior)), so each call writes only buffers that no other running call uses.
A batch of `find_first_not_within_max_weight` runs each of its workers on its own thread, and gives each worker its own copy of the planning buffer, whose cached step serves only the queries of that worker; the copy holds a few small tables.
The copy starts from the initial step `(0, 1)`, rather than the cached step of the shared buffer, since NumPy may copy without the global interpreter lock while a single query writes that step.
The copy thus depends on nothing that another thread writes.
A batch of `get_min_weights` caches no steps, and writes none of the buffers that it shares.
A single query calls its compiled search from Python without releasing the global interpreter lock, so its compiled calls hold the lock while they read and write the shared buffer.
Two single queries interleave those reads and writes only when the search runs as plain Python or in free-threaded Python.
A cached step is written as two entries, so an interleaved read can pair the layer of one step with the number of completed sets of another.
Every step that the binary search of steps returns, like the initial `(0, 1)`, has a layer of the table and between one and all of its sets completed.
So any such pair `(w, j)`, and also `[w, j - 1]`, is a valid entry of the bounds, which never change.
A query reads each entry once and reuses the pair only if those bounds show that it is the stopping step, which is unique since the bounds never decrease; otherwise it finds the step itself.

A single query first looks up the words of weight at most one.
The lookup settles the query if it finds such a word, or if the maximum weight is below two.
Otherwise, and for every batch query, the query takes the **route** for its maximum weight: a family of search bases, with its packed rows and planning buffer, which [_brouwer_zimmermann/coset_routes.py](_brouwer_zimmermann/coset_routes.py) chooses once for each maximum weight ([Heuristics and cost models](#sec-heuristics)).
A batch query takes the route once for the whole batch, and only then splits the batch across threads ([Behavior that spans modules](#sec-cross-file-behavior)).
For the CSS weight on a CSS state, `CosetLeaderSearch` gives the X parts and the Z parts of a batch to their own searches and routes.

On a **route by tails** ([_brouwer_zimmermann/coset_routes.py](_brouwer_zimmermann/coset_routes.py)), the queries weigh words by their tails ([Packed enumeration with pivot-column deletion](brouwer_zimmermann.md#sec-packed-enumeration)).
They pass the family's **record of tails** to the compiled searches, which Numba compiles separately for searches with and without a record, so the choice adds no cost per word.
The record holds the rank of each search basis, the tails of its rows, and the tails of the offsets of the words with unit syndromes on it.
Reducing a word to its offset is linear, so a query finds the tail of its offset by summing these tails for the set bits of its syndrome, without reading the pivots.
The record also holds the completion tables that the routes of the family ask for.
The routes build the tails of a family and the tables of each search basis only once, for the first route that needs them.
They build new tables in the array of a new record, which copies the earlier tables; the old record keeps those until the routes replace it.
A query by tails skips completions by tables in the layers of two or more rows of a search basis that has tables, and scans its other layers without tables.
It rebuilds its lightest word once, with the full rows, from the word's search basis and support.
The search of Pauli errors by CSS weight has no routes by tails, since the CSS weight of a word depends on which of its deleted pivot columns lie in the X part.

<a name="sec-work-estimates"></a>
## Work estimates

Searches count their work in **candidate/set evaluations**: examinations of one candidate ([Systematic bases and information sets](brouwer_zimmermann.md#sec-information-sets)) in one search basis.
To choose between families of search bases, and to decide whether optional steps, such as building a family or asking for automorphisms, pay off ([Heuristics and cost models](#sec-heuristics)), a search estimates its work in this unit.
If `(t*, j*)` is the first step ([The stopping certificate](brouwer_zimmermann.md#sec-stopping-certificate)) after which the certificate of a family of `m` search bases, rounded as in [Rounding the certificate to a proven weight multiple](brouwer_zimmermann.md#sec-weight-multiples), reaches `U`, the estimate is

$$
W = m\sum_{w=1}^{t_* - 1} \binom{r}{w} + j_* \binom{r}{t_*}.
$$

Here `r` is the dimension of `V`, which is the number of rows of each search basis, and `U` is the weight of the best witness ([Upper bounds and lower certificates](brouwer_zimmermann.md#sec-bounds-and-certificates)), or `t + 1` for a count of the words of weight `t`.

- An automorphism family scans one search basis, and the certificate of all its images advances once per layer ([Images of an information set under automorphisms](brouwer_zimmermann.md#sec-automorphisms)), so its estimate is `W = sum_{w=1}^{t*} binom(r, w)`.
- The estimate of a coset query at maximum weight `ω` sums from layer zero, the offset, to the first step whose bound exceeds `ω`, and, like the query, omits the rank-deficient bases that add nothing to that bound.
  If the coset has no word within `ω`, the query examines or skips exactly that many words besides the word of its syndrome ([Coset searches](#sec-coset-searches)), and otherwise at most that many.

An estimate is pessimistic, since it assumes that no lighter witness turns up, and it is not a runtime guarantee, since runtime also depends on building the bases and on the width of packed words.
These estimates come from the step plans in [_information_sets/certificates.py](_information_sets/certificates.py), which `estimate_automorphism_family_work` in [_information_sets/automorphism_families.py](_information_sets/automorphism_families.py) uses for an automorphism family.
A distance search on threads computes its estimates from `U` after whole layers, never from the measured counts of a layer split across threads ([Behavior that spans modules](#sec-cross-file-behavior)).
This meets the requirement "Decide only from what a layer leaves the same on any number of threads" of [Correctness requirements](#sec-requirements).

<a name="sec-heuristics"></a>
## Heuristics and cost models

Every family gets the certificate of its own verified ranks and maximum coverage, or, for an automorphism family, of its verified automorphisms, so the heuristics below change how much work a search does, not whether its certificate holds.
With a cutoff above one, they can change which witness at or below the cutoff a search returns ([Behavior that spans modules](#sec-cross-file-behavior)).
A route of a coset search can change which word and which lower bound a query returns, within the contract of `MinWeightBound` (below).
The thresholds, limits, and coefficients of the heuristics are fields of `SearchTuning` in [_tuning.py](_tuning.py).
A search reads them from its **tuning**, an instance of `SearchTuning`, as the module docstring of [_tuning.py](_tuning.py) says.
A heuristic must also meet the thread requirements in [Correctness requirements](#sec-requirements), such as "Decide only from what a layer leaves the same on any number of threads".

Some fields are thresholds that gate optional steps, such as building a family of search bases, asking for automorphisms, or predicting the cost of completion tables.
A step can save at most the work that it acts on, so its gate lets it run once an estimate of that work ([Work estimates](#sec-work-estimates)) reaches the cost of the step.
The threshold need match that cost only to an order of magnitude.
The Retuning section of [_tuning.py](_tuning.py) defines the other classes of fields, such as budgets and rough coefficients, and says how the defaults are set.
The [code standard](../../../../docs/source/contributing/standards/code.rst#code-organization) says when to change them.

The heuristics decide the following, and the docstrings of the named modules give their rules:

- **Families of distance searches and counts** ([_information_sets/basis_families.py](_information_sets/basis_families.py)) are built in stages, in this order:
  1. The disjoint packing packs disjoint information sets greedily, and tries other column orders while it packs fewer than could fit.
     It also infers the divisor `D = 2` of [Rounding the certificate to a proven weight multiple](brouwer_zimmermann.md#sec-weight-multiples).
  2. Pruning drops the rank-deficient search bases that cannot raise the certificate before the information sets alone certify `U`, so it saves their scans and loses nothing.
  3. The overlapping stage builds a family of up to `max_information_sets` overlapping information sets, once the search is costly enough to repay building it, and keeps the family only if it does less work.
  4. The partitioning stage finds families of bounded coverage by the matroid partitioning of Section 5.1 of Lisoněk and Trummer ([References](brouwer_zimmermann.md#sec-references)), in [_information_sets/matroid_partition.py](_information_sets/matroid_partition.py), once the search is costly enough to repay partitioning.
     It keeps the family with the least work if that family does less work, and skips coverages at which no family could do less work; skipping them leaves its choice unchanged.
- **Automorphism families** ([_brouwer_zimmermann/distance.py](_brouwer_zimmermann/distance.py) and [_information_sets/automorphism_families.py](_information_sets/automorphism_families.py)): when a distance search switches to the images of one information set, and which set it scans, as [When a search uses an automorphism family](brouwer_zimmermann.md#sec-automorphism-gate) and [Choosing the scanned set](brouwer_zimmermann.md#sec-scanned-set) say.
- **The routes of coset searches** ([_brouwer_zimmermann/coset_routes.py](_brouwer_zimmermann/coset_routes.py)) choose a route for each maximum weight of a coset search ([Coset searches](#sec-coset-searches)): a family of search bases, and whether the queries weigh words by their tails and skip completions by completion tables.
  Queries predicted to examine few words with the disjoint family take that family.
  Other queries may take a maximum disjoint family, which matroid partitioning finds, or an overlapping one.
  In a search by Hamming weight, queries predicted to examine many words also weigh words by their tails and, where the tables fit, skip completions by tables, since only such queries repay the cost of the tables.
  A route cannot change whether a coset has a word within the maximum weight, or the minimum weight of a coset up to it.
  But it can change which word and which lower bound a query returns, within the contract of `MinWeightBound` ([Families for coset searches](brouwer_zimmermann.md#sec-coset-families) and [Tables in coset searches](brouwer_zimmermann.md#sec-completion-cosets)).
  So a route depends only on the code, the maximum weight, and the tuning, as "Keep coset queries reproducible" of [Correctness requirements](#sec-requirements) requires.
- **Completion tables** ([_information_sets/completion_bounds.py](_information_sets/completion_bounds.py)): whether a distance search or count uses tables on a layer of a search basis, as [When a search uses the tables](brouwer_zimmermann.md#sec-completion-gate) says.

Two decisions rest on weak estimates, and are the known weak spots of the heuristics:

- The gate of the partitioning stage charges `partition_work_ratio` evaluations for each unit of a rough formula for the cost of partitioning (`_PartitionPlan` in [_information_sets/basis_families.py](_information_sets/basis_families.py)).
  The actual cost of a unit varies widely, even between codes of the same size.
  The estimated work of a search can also far exceed the work that it does, so a search can pay for partitioning and then need little work.
- The cost model of completion tables decides near break-even from rough coefficients, so its decisions there can go either way.

<a name="sec-cross-file-behavior"></a>
## Behavior that spans modules

- **Cutoff.**
  The docstring of `get_distance_from_generators` in [distances.py](distances.py) states the contracts of `cutoff`, of its early exit, and of `max_weight`, which the other distance functions share.
  The module docstring of [_brouwer_zimmermann/distance.py](_brouwer_zimmermann/distance.py) lists where a BZ search checks `cutoff`.
- **Weight limit.**
  The distance functions pass `max_weight+1` to BZ as an upper bound, as though a witness of that weight were known, so that it stops once its certificate reaches that bound.
  They clamp the results of the other methods to `max_weight+1`.
  They also cap `cutoff` at `max_weight`, since a higher cutoff would end the search at once on the assumed witness.
- **Units.**
  Binary input (`symplectic=False`) is a classical problem, or a pure-X or pure-Z problem with one bit per qubit, and symplectic input (`symplectic=True`) has general Pauli rows.
  For symplectic input, `method="brute_force"` uses symplectic weights and the original `cutoff`, while BZ:
  - maps the rows by `T` ([Pauli weight as Hamming weight](brouwer_zimmermann.md#sec-pauli-weight));
  - doubles `cutoff` and the bound of a weight limit;
  - passes the proven weight divisor two ([Rounding the certificate to a proven weight multiple](brouwer_zimmermann.md#sec-weight-multiples));
  - halves the result.
- **Independence.**
  [distances.py](distances.py) makes the generators of the caller independent before every BZ and brute-force search of the distance functions, including those that `method="auto"` runs through [_auto.py](_auto.py).
- **Resumable layers.**
  The module docstring of [_brouwer_zimmermann/distance.py](_brouwer_zimmermann/distance.py) says how a distance search prepares, exits, and advances.
  A compiled scan returns after each chunk of its work, and the next call resumes the layer from the scan's position: its support, the XORs of its prefixes, and its depth.
  Each advance of a sector's search scans one layer, or the leading search bases of that layer.
  Once the search bases that it scans have completed the layer, it may raise the lower bound ([The stopping certificate](brouwer_zimmermann.md#sec-stopping-certificate)), but it moves on to the next layer only once every search basis has.
  If a scan stops at the cutoff or raises an exception, the advance leaves the lower bound and the next layer as they were before that scan, but keeps any earlier switch to an automorphism family ([Images of an information set under automorphisms](brouwer_zimmermann.md#sec-automorphisms)).
  A later advance restarts the layer from its first support, unless the search has finished, as it has after a stop at the cutoff.
  After an exception, a witness that the interrupted scan found may be missing from the `U` that the sectors share, so build a new search before searching again.
- **Threads.**
  A search scans a layer of a set on the `num_threads` threads of its tuning when the layer is costly, as the comment on `search_chunk_exponent` in [_tuning.py](_tuning.py) defines.
  If the layer needs new completion tables, the search first builds them on up to that many threads, one block per work item.
  Each worker needs its own temporary storage, including a tile of up to 4 MiB.
  The limit on table bytes covers the completed tables, not this storage.
  - *Scan work items.*
    The layer splits into **work items**: for a layer of `w` rows, an item holds the supports that share their first `k` rows, with `k ≤ w - 2`.
    So every completion that completion tables skip ([Skipping completions by completion tables](brouwer_zimmermann.md#sec-completion-tables)) lies in the same item as its prefix.
    The items partition the supports that a scan of the layer weighs or skips, and the prefixes at which it looks up bounds.
    Through [_threads.py](_threads.py), the threads claim ranges of consecutive items, in the order in which a scan steps through the layer.
    They scan one set at a time, in the order of the sets, so each advance and its certificate are those of one thread.
  - *The shared `U`.*
    Each thread lowers `U` under a lock after each chunk, and starts its next chunk from the current `U`, which lets it skip more than an older `U` would.
    Every value of `U` is the weight of an eligible word of some sector, or the caller's upper bound, so whichever value a chunk starts from, it skips only words that cannot lower `U`.
    After the layer, `U` is the least of its value before the layer and the weights of the eligible words of the layer, as on one thread.
    So every later decision, such as completion tables and the switch to an automorphism family, is that of one thread.
  - *Stops.*
    The thread that brings `U` to the cutoff stops the others after their chunks.
    The witness, and so the result of an early exit, can then depend on the timing of the threads, though its weight still lies between the distance and the cutoff.
    An exception in any thread, such as a keyboard interrupt in the calling thread, also stops the others after their chunks, and is raised again once they have returned.
    Only in narrow windows, which a comment in `run_work_items` of [_threads.py](_threads.py) describes, can a further interrupt end the search while threads still run.
- **Coset batches on threads.**
  The batch queries of `CosetLeaderSearch` run each batch of a BZ coset search through [_threads.py](_threads.py).
  With more than one thread, the calling thread searches the batch alone until the queries of the batch have done a **split work** of `num_threads << search_chunk_exponent` units, as the comment on `search_chunk_exponent` in [_tuning.py](_tuning.py) defines them.
  Threads then search the rest of the batch in blocks.
  A batch query takes its route before its threads start, so no thread builds tails or tables.
  The batch loops of its queries run without the global interpreter lock.
  The answer for a syndrome depends only on the code, the maximum weight, the tuning, and, in `get_min_weights`, its floor ([Correctness requirements](#sec-requirements)), so the weights of `get_min_weights` are those of one thread on any split.
  `find_first_not_within_max_weight` returns the first syndrome in batch order without a word within the maximum weight, and its bound and lightest word, as one thread would, since every block before the first block that ends the batch runs (the docstrings of `run_blocks` and `run_items_until_first` in [_threads.py](_threads.py)).

<a name="sec-requirements"></a>
## Correctness requirements

A change may use other representations, certificates, and search strategies, but must meet these requirements for the nontrivial problems of [The distance problem](brouwer_zimmermann.md#sec-problem):

- **Search `V \ S`.**
  Transformations must preserve `V` and `S`, or an equivalent representation of `V \ S`, such as the label test of [Quotient labels for the stabilizer test](brouwer_zimmermann.md#sec-quotient-labels).
- **Keep weights in one unit.**
  Candidate weights, certificates, cutoffs, and results must be in the same unit, which requires restoring the pivot ones ([Packed enumeration with pivot-column deletion](brouwer_zimmermann.md#sec-packed-enumeration)) and converting between Pauli and Hamming weights ([Behavior that spans modules](#sec-cross-file-behavior)).
- **Use only justified certificates.**
  A certificate `L` must hold for every eligible word lighter than `U`, and need not hold for heavier ones, so a search reports the bound `min(L, U)`, not `L` ([Certificates and contracts](brouwer_zimmermann.md#sec-completion-contracts)).
  It relies on block ranks, coverage, and completed layers ([Search bases and rank-deficient blocks](brouwer_zimmermann.md#sec-search-bases), [The stopping certificate](brouwer_zimmermann.md#sec-stopping-certificate), and [Overlapping search bases](brouwer_zimmermann.md#sec-overlapping-bases)), and may overestimate coverage but never underestimate it; a coset search may use any family of its code, with that family's ranks and coverage.
  Rounding needs a congruence of every eligible weight: a common divisor, or, only in a coset search, where every word is eligible, the parity of a coset of an even code ([Rounding the certificate to a proven weight multiple](brouwer_zimmermann.md#sec-weight-multiples)).
  A certificate from another CSS sector needs a justification in the sector where it is applied.
  A certificate from the images of an information set, as in an automorphism family, needs verified automorphisms, and needs every examined eligible word to lower `U` ([Images of an information set under automorphisms](brouwer_zimmermann.md#sec-automorphisms)).
- **Skip only words that a bound proves heavy enough:** at least `U` in a distance search ([Skipping completions by completion tables](brouwer_zimmermann.md#sec-completion-tables)).
  Coset tails must keep every column but the pivots ([Packed enumeration with pivot-column deletion](brouwer_zimmermann.md#sec-packed-enumeration)).
  A coset query of maximum weight `ω` skips at `h(ω)`, never `h(ω) - 1`, and reports `R` only if it skipped a word.
  Completion bounds need:
  - a minimum over every remaining pair of rows;
  - disjoint blocks;
  - exactly `w` pivot ones, which holds only in an information set, or the coset scans' bound on pivot ones;
  - the rows of their own search basis, in scan order.
- **Find minimum weights of cosets exactly up to `ω`.**
  A search may stop only at a step whose bound reaches `U`, or within a step once `U` is at most the bound of the step before or the floor of the search: `w_x` in the search of the Z part for the CSS weight ([Minimum weights of cosets](brouwer_zimmermann.md#sec-coset-min-weights)), and zero otherwise.
  Its scans may keep only words lighter than its incumbent, and its tables may skip only at the incumbent or at the weight of a lighter word that the scan has found ([Minimum weights of cosets](brouwer_zimmermann.md#sec-coset-min-weights)).
- **Keep the strict stop of counting.**
  A count of the words of weight `t` must also exhaust the words of weight exactly `t`, so it stops only at a step whose bound exceeds `t`, never at equality, and skips only completions heavier than `t` ([Skipping completions by completion tables](brouwer_zimmermann.md#sec-completion-tables)).
  It counts each word of weight `t` only at the first step that visits it, and runs the steps in order ([Counting logical operators](brouwer_zimmermann.md#sec-counting)), so a count that stops within a layer counts each such word once.
  The certificate of a count uses the ranks and actual coverage of its family; the target `t+1` only steers the stages that build basis families, and does not enter the certificate.
- **Keep coset queries reproducible.**
  The family and tables that answer a query must depend only on the code, the maximum weight, and the tuning, not on earlier queries, since the certifier's counterexamples report a query's word and bound.
  A query therefore uses tables only on the search bases that its own route asks for (step 4 of the module docstring of [_brouwer_zimmermann/coset_routes.py](_brouwer_zimmermann/coset_routes.py)).
  The record of tails that it reads may also hold tables of other search bases ([Coset searches](#sec-coset-searches), and the module docstring of [_brouwer_zimmermann/coset_routes.py](_brouwer_zimmermann/coset_routes.py)).
  - Since the batch loops of coset searches run without the global interpreter lock, every call of such a loop, on any number of threads, writes only buffers that no other running call uses ([Coset searches](#sec-coset-searches)).
    A call writes only buffers that its own worker owns, and its own rows of an output that the calls of a batch share; the docstrings of the loops in [_brouwer_zimmermann/coset.py](_brouwer_zimmermann/coset.py) say which buffers each writes.
    A copy of the planning buffer that a worker owns starts from the first step, and no call writes the shared planning buffer.
    A test of [_brouwer_zimmermann/coset_test.py](_brouwer_zimmermann/coset_test.py) runs batches with every array of the search read-only, so that numba rejects a write to one in any branch of compiled code, and checks that the arrays are unchanged.
    Review checks the writes that this misses.
    Numba compiles some writes to read-only arrays anyway, such as those through `.flat`, `np.ascontiguousarray`, `np.asfortranarray`, `np.nditer`, or `np.fill_diagonal`.
    The test does not mark the buffers that a batch makes for its workers: the lightest word and the copy of the planning buffer of each worker, and the shared weights whose rows the calls write.
    The test also misses paths that the tests do not run with the arrays read-only, and, in plain Python, writes that tests do not run.
    Review checks that each worker writes only its own buffers, and each call only its own rows.
  - The routes of [_brouwer_zimmermann/coset_routes.py](_brouwer_zimmermann/coset_routes.py) choose each route once, under a lock, and build there, once each, the families other than the disjoint one and each record of tails.
    A batch query takes its route before its threads start ([Behavior that spans modules](#sec-cross-file-behavior)).
    A record of tails never changes once a query may read it: a route that needs new completion tables gets a new record of its family, which copies the earlier tables and their layout ([Coset searches](#sec-coset-searches)).
- **When splitting coset batches, count only work done without the global interpreter lock.**
  The batch loops count as work only what they do without the global interpreter lock, in the units that the comment on `search_chunk_exponent` in [_tuning.py](_tuning.py) defines ([Behavior that spans modules](#sec-cross-file-behavior)).
  That work decides when [_threads.py](_threads.py) moves the rest of a batch to threads, so this rule keeps the speed of the split, not its answers, which are those of one thread on any split.
- **Finish building the completion tables before scanning.**
  The entries of a block depend only on the input rows and the columns of that block ([Tables and lookups](brouwer_zimmermann.md#sec-completion-lookups)).
  Workers read the same rows and offsets, use private scratch arrays, and fill disjoint ranges of a single newly allocated array.
  Each block is claimed once, and only a successful return from all workers makes the tables available to a scan.
  Tests compare the entries with a serial build.
- **Keep the scans of a layer splittable across threads** ([Behavior that spans modules](#sec-cross-file-behavior), "Threads").
  The scans are the compiled scans of a whole layer and of a range of work items of a distance search, in [_brouwer_zimmermann/affine_search.py](_brouwer_zimmermann/affine_search.py); a change to their shared body affects both.
  The coset scans split no layer.
  A scan's position is its support, the XORs of its prefixes, and its depth (the number of rows it has fixed).
  It reads no entry of the support or of the prefix XORs beyond that depth.
  Besides its position, it carries only three things: values derived from its position and from data that no thread writes during the layer, such as the number of pivot rows among its fixed rows; the counts of its work; and its copy of `U`, which starts at the `U` it is given and only falls.
  It must visit the supports of each work item together, in the lexicographic order in which the distance search numbers the items, and skip only supports that share the first `w - 2` rows of its current support.
  Unless it stops at the cutoff, each chunk is exact from any starting `U'`.
  It returns the minimum of `U'` and the weights of the eligible words of its supports, and skips only words of weight at least its current `U`.
  Tests on threads and work items check that work items cover a layer once, in scan order.
  They also compare searches and scans on threads with those on one thread: their distances, their bounds after each layer, and, from a shared `U` that the layer does not lower, the totals of supports weighed and skipped and of bounds looked up.
  Tests of results can miss a race or an abort, so each of these rules says what checks it:
  - The compiled scans decide to skip or prune only from their position, the values they carry, and data that no thread writes during the layer.
    Review checks this.
  - The compiled scans write only to arrays that their caller gives the thread that runs them, such as its support and prefix XORs.
    A test of [_brouwer_zimmermann/distance_test.py](_brouwer_zimmermann/distance_test.py) runs the threads with every array of the search read-only, so that numba rejects a write to one in any branch of compiled code, and checks that the arrays are unchanged.
    It misses the same kinds of writes as the test of coset batches under "Keep coset queries reproducible".
    It also does not mark the arrays that each thread of a split layer gets for itself: the thread's support and prefix XORs, and the work items that it scans.
    Review checks the writes that the test misses, and that each thread writes only its own arrays.
  - Other code that threads run writes shared state only under a lock, through thread-safe objects, or under its own key.
    The shared `U`, the claims of items, the stop event, and the result of a row of a coset batch that ends the batch are written in these ways.
    Review checks this.
  - The shared `U` is lowered only as a minimum, under the lock.
    Review checks this.
  - Code that threads run calls no numba-parallel code, and reads the tuning only from its search.
    The [code standard](../../../../docs/source/contributing/standards/code.rst#code-organization) states these rules for the whole package, and the docstring of [_thread_rules_test.py](_thread_rules_test.py) says which tests check them.
    The docstrings of [_threads.py](_threads.py) say why the rules hold.
    Review checks both rules on paths that tests do not run on threads.
- **Decide only from what a layer leaves the same on any number of threads** ([Behavior that spans modules](#sec-cross-file-behavior), "Threads").
  After the layer of a set, `U` and the lower bound are those of one thread, and so are the estimates derived from them, such as the work of the next layer and the work of an automorphism family.
  Every later decision, such as the sets that a layer scans, completion tables, the switch to an automorphism family, and the choices of `method="auto"` (the module docstring of [`_auto.py`](_auto.py)), reads nothing else that the layers leave.
  None may read what depends on the timing of the threads, such as `U` during the layer of a set, how far the layer of a set has got, or the counts of supports that a split layer weighs, looks up, and skips, which depend on when `U` falls.
  A split layer that stops at the cutoff leaves a `U` that can depend on that timing, but the search then ends, with `U` as the result of an early exit.
  The lower bound counts the layer of a set only once every work item of that layer has run.
  An advance of the search does the same: it raises the lower bound only after scanning each set that it counts.
  A test of [_brouwer_zimmermann/distance_test.py](_brouwer_zimmermann/distance_test.py) compares the bounds, best weights, and switches after each layer with those of one thread.
- **Preserve the return contract.**
  Return `max_weight+1` if every nontrivial word is heavier than `max_weight`, and otherwise the exact minimum, unless `cutoff` (capped at `max_weight`) permits an early exit at a known eligible witness of weight at most `cutoff` ([Behavior that spans modules](#sec-cross-file-behavior)).

Tests check these requirements, against exhaustive enumeration where they can, and each such test cites this section in its docstring.
Helper tests check current interfaces, and tests of heuristics check that each heuristic decides chosen cases as intended.
So neither makes a packing order or optimization a requirement, and a deliberate change of a heuristic may need new cases.
