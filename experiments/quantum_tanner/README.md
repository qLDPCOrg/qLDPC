# Quantum Tanner codes

This experiment searches over small quantum Tanner codes, which [arXiv:2202.13641](https://arxiv.org/abs/2202.13641) introduced.
The search builds codes from finite groups and pairs of classical local codes.
Each code is defined by two symmetric subsets of a group, that is, subsets closed under inverses.
The search either enumerates these subsets or draws them with `codes.QTCode.random`, as described below.
The sizes of the subsets are the block lengths of the two local codes, whose bits are labeled by the members of the subsets.
See the docstrings of `codes.QTCode` and `objects.CayleyComplex` for the construction.
The search builds the parity checks of its codes from minimum-weight bases of their local check spaces, as `codes.QTCode` does by default, and saved codes record this choice.
The [experiments index](../README.md) says which scripts use GAP, what happens without it, and where results go.
Run the commands below from the root of the repository.

The options of `run_search.py` choose the groups, the local codes, and the complex on which the codes live:

- `--groups` chooses between all groups of order at most `--max-order` in the SmallGroups library (the default), and the dihedral groups of orders 6 to `--max-order`, which are the symmetry groups of regular polygons.
  [arXiv:2508.05095](https://arxiv.org/abs/2508.05095) uses dihedral groups for the expansion of their Cayley graphs.
- `--base-codes` lists the classical base codes, by default the Hamming codes, Cordaro-Wagner codes, and modified Hamming codes called "Mittal" codes in `BASE_CODE_IDS`.
  Identifiers such as `Random-5-3-0` name random codes, here with 5 bits and 3 parity checks; `saved_codes.py` lists all identifiers.
- `--pairs` chooses the pairs of local codes.
  By default, each base code is paired with its dual.
  With `--pairs all`, the pairs are every ordered pair of codes with equal block lengths among the base codes and their duals, so that local codes need not be dual, as in arXiv:2508.05095.
- By default, the codes live on the quadripartite Cayley complex of [arXiv:2206.07571](https://arxiv.org/abs/2206.07571).
  This complex is built on four copies of the group, so the subsets need not satisfy the Total No Conjugacy condition, which the bipartite complex of arXiv:2202.13641 requires.
  With `--bipartite`, the codes live on the bipartite complex instead.
  A code on the bipartite complex has at most as many qubits as the code with the same subsets on the quadripartite complex, and often half as many.
  The search tries up to `saved_codes.MAX_TNC_ATTEMPTS` seeds per random sample to find subsets that satisfy the Total No Conjugacy condition, and skips the sample if none of them does.
  A rerun tries skipped samples again.
- By default, the subsets may contain the identity element of the group.
  With `--exclude-identity`, they exclude it, as in arXiv:2508.05095, which defines Cayley graphs by generating sets without the identity element.
  The identity would add a loop at every vertex.

With these choices, the search covers codes like those of arXiv:2508.05095, together with others.
By default, the search differs from that work in four ways, and with `--exclude-identity`, in the last three:

- The subsets may contain the identity element, so the search includes codes that arXiv:2508.05095 does not consider.
  On some groups, these include bipartite codes.
  A symmetric subset with an odd number of elements contains an element that is its own inverse.
  In a dihedral group of order 2m with odd m, that element can be the identity, and any other such element is a reflection.
  Hence the search finds bipartite codes on such groups, which Lemma 3 of arXiv:2508.05095 rules out for subsets without the identity element.
- The two subsets need not generate the group.
  The complex then keeps only the component that contains the identity element.
- The dimensions of paired local codes need not add up to their block length, whereas they do in arXiv:2508.05095.
- Random local codes come from `codes.ClassicalCode.random`, which draws parity check matrices without zero rows or columns, possibly of less than full rank.
  In contrast, arXiv:2508.05095 draws codes with generator matrices in systematic form.
  Small sizes allow few parity check matrices without zero rows or columns, so small random codes often coincide.
  For example, every code `Random-3-1-{i}` is the same, since `[[1, 1, 1]]` is the only parity check matrix with 1 row, 3 columns, and no zero rows or columns.

For each group, pair of local codes, and complex, the search enumerates all pairs of symmetric subsets of the required sizes if there are at most `--num-samples` of them.
On the bipartite complex, it keeps only the pairs that satisfy the Total No Conjugacy condition.
Otherwise, the search draws `--num-samples` random pairs.
Enumeration thereby never constructs more codes than random sampling would, and its results are complete and free of repeated subsets.
The sample identifier of a saved code, described below, tells whether its subsets were enumerated or drawn at random.
For a group, pair of local codes, and complex whose pairs are enumerated, once the search has finished without failures, the frequencies of code parameters among their enumerated files are the fractions of enumerated pairs that give these parameters.
On the bipartite complex, these are the pairs that satisfy the Total No Conjugacy condition.
The pairs are not reduced by automorphisms of the group, so equivalent codes are counted separately.

Random sampling has two limitations.
First, `abstract.Group.random_symmetric_subset` does not draw subsets uniformly.
The frequencies of code parameters among random samples therefore reflect this sampler, rather than the fractions of pairs of symmetric subsets that give these parameters.
Second, different seeds can draw the same subsets, and thereby the same code.

The generating data of a saved code are its subsets, its local codes, and its complex, and saved codes count as distinct if their generating data differ.
Different generating data can still give the same code, which then has several rows in the summary below.
They can also give codes that are equivalent up to a permutation of qubits.
With default settings, 40 of the search's 162 choices of group and local codes have no samples.
The search enumerates the pairs of subsets for 89 choices, which gives 2,223 codes.
It draws 100 random samples for each of the other 33 choices, and saves 5,523 codes in total, of which 4,953 are distinct.

1. `run_search.py` constructs codes for every group and pair of local codes, and saves each code to a JSON file in `results/codes/`.
   Groups without symmetric subsets of the required sizes have no samples.
   For example, such groups are too small, or with `--exclude-identity`, they have odd order while a local code has odd block length.
   On the bipartite complex, the search also skips some groups whose subsets cannot satisfy the Total No Conjugacy condition (see `get_search_space` in `run_search.py`).
   File names identify the group, local codes, and complex of each code, and whether the search excluded the identity element, and end with a sample identifier.
   This identifier is `r{index}` for a random sample, whose seeds are determined by the rest of the file name and the index, and `e{index}` for the subsets at an index in the enumeration of pairs of subsets (see `saved_codes.get_subset_pairs`).
   A results directory can hold both kinds of samples of the same group and local codes, such as after a change of `--num-samples`.
   Codes that already have a file are skipped, even if that file used a different `--num-trials`, unless `--overwrite` is passed.
   Each code is written to a temporary `*.tmp` file and then renamed, so an interrupted search leaves no partial code file.
   Leftover `*.tmp` files are ignored by the other scripts, and overwritten when the search resumes.
   Run one search per results directory at a time.
2. `compute_distances.py` computes exact distances of the distinct saved codes with `k > 0`, with the connected-cluster search of `qldpc`, and appends them to `results/exact_distances.csv`.
   Each computation runs in its own process, which is stopped after `--time-limit` seconds.
   The script resumes where it left off, and a rerun with a longer `--time-limit` retries the codes that were stopped.
   This step is optional.
3. `collect_results.py` summarizes the saved codes in `results/codes.csv`, with one row per distinct code that has `k > 0`.
   Each row summarizes the copies of one code, which are the saved files with the same generating data.
   Its columns are `group, group_order, code_a, code_b, complex, contains_identity, sample, num_copies, n, k, d, d_kind, num_trials, stabilizer_weight`.
   Here `contains_identity` says whether a subset of the code contains the identity element, `sample` is the sample identifier of the first copy (see the `collect_results.py` docstring for the order of copies), `num_copies` counts the saved copies of the code, and `stabilizer_weight` is the maximum weight of a parity check (stabilizer generator) of the code.
   The distance `d` is exact if `d_kind` is `exact`, and otherwise it is the smallest upper bound among the saved copies of the code.
   A row attributes a code to its first copy, which can belong to another group, other local codes, or a search with another choice of identity exclusion.
   Frequencies of parameters for a given group and local codes therefore come from the saved files rather than from rows of `codes.csv`.
4. `verify_codes.py` checks that every saved code can be loaded, that it records minimum-weight local checks, and that regenerating it from its file name reproduces it.

```bash
python experiments/quantum_tanner/run_search.py --workers 8
python experiments/quantum_tanner/compute_distances.py --workers 8
python experiments/quantum_tanner/collect_results.py
python experiments/quantum_tanner/verify_codes.py
```

To try the pipeline cheaply first, write a small search to a new private scratch directory:

```bash
RESULTS=$(mktemp -d)
python experiments/quantum_tanner/run_search.py --max-order 6 --num-samples 2 --num-trials 10 --results-dir "$RESULTS"
python experiments/quantum_tanner/compute_distances.py --time-limit 10 --results-dir "$RESULTS"
python experiments/quantum_tanner/collect_results.py --results-dir "$RESULTS"
python experiments/quantum_tanner/verify_codes.py --results-dir "$RESULTS"
```

A search like that of arXiv:2508.05095 uses dihedral groups, the bipartite complex, subsets without the identity, and all pairs of equal block length among some local codes and their duals.
Here, the local codes are the Hamming code with block length 3 and three random codes with block length 5:

```bash
python experiments/quantum_tanner/run_search.py --groups dihedral --max-order 20 --bipartite --exclude-identity \
    --pairs all --base-codes Hamming-2 Random-5-2-0 Random-5-2-1 Random-5-2-2 --workers 8
```

With default settings, the search covers the 18 groups of order at most 10.
Each code requires a randomized distance bound with `--num-trials` trials, so a full search can take many CPU-hours.
These bounds are randomized without a seed, so they can differ between runs for the same code.
`verify_codes.py` does not check them.
Saved code files record `d` as `nan` for codes with no logical qubits, and `compute_distances.py` and `collect_results.py` skip such codes.

The cost of an exact distance grows rapidly with the distance and the weights of parity checks, and is hard to predict from the number of qubits.
Among codes of the default search, with up to 490 qubits, many exact distances take seconds, whereas some take minutes or more.
Randomized bounds can be far from exact distances, especially with few trials.
For example, the default search saves one code for `SmallGroup-7-1` and `Mittal-6`, with sample identifier `e0`.
It has 252 qubits and distance 16, whereas single runs with `--num-trials 100` bounded its distance by values up to 29.

Verification requires `codes.QTCode.random` to sample the same code for the same seed, enumerated subsets to be listed in the same order (see `saved_codes.get_symmetric_subsets`), and local codes to be constructed in the same way, so codes saved with a different version of `qldpc` may fail verification.
