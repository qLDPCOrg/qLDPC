# Quantum Tanner codes

This experiment searches for small quantum Tanner codes ([arXiv:2202.13641](https://arxiv.org/abs/2202.13641)), each built from a group, two subsets of it, and two classical codes.
[`run_search.py`](run_search.py) describes the search and its options.

Run these commands from the root of the repository.
A trial run in a scratch directory:

```bash
RESULTS=$(mktemp -d)
python experiments/quantum_tanner/run_search.py --groups dihedral --max-order 6 --base-codes Hamming-2 --num-samples 2 --num-trials 10 --results-dir "$RESULTS"
python experiments/quantum_tanner/compute_distances.py --time-limit 10 --results-dir "$RESULTS"
python experiments/quantum_tanner/collect_results.py --results-dir "$RESULTS"
python experiments/quantum_tanner/verify_codes.py --results-dir "$RESULTS"
```

The default search takes many CPU-hours, and needs [GAP](../../docs/source/installation.rst#installation-gap) with GUAVA for its Cordaro-Wagner codes:

```bash
python experiments/quantum_tanner/run_search.py --workers 8
python experiments/quantum_tanner/compute_distances.py --workers 8
python experiments/quantum_tanner/collect_results.py
python experiments/quantum_tanner/verify_codes.py
```

A search like that of [arXiv:2508.05095](https://arxiv.org/abs/2508.05095):

```bash
python experiments/quantum_tanner/run_search.py --groups dihedral --max-order 20 --bipartite --exclude-identity \
    --pairs all --base-codes Hamming-2 Random-5-2-0 Random-5-2-1 Random-5-2-2 --workers 8
```

By default, the search writes each constructed code to its own JSON file in `experiments/quantum_tanner/results/codes/`.
`collect_results.py` writes one row per distinct set of generating data with `k > 0` to `experiments/quantum_tanner/results/codes.csv`, merging the files that share it; `num_copies` counts them, and `d_kind` says whether `d` is exact or an upper bound.
The optional `compute_distances.py` gives exact distances for the codes it finishes within its time limit.

Pitfalls:

- The distances of `run_search.py` are upper bounds from unseeded random trials, so they can be far from exact and differ between runs.
- Codes made with groups from GroupNames.org can fail verification on a machine that uses GAP's groups.
- Codes saved with another version of `qldpc` can fail verification.
- For frequencies of code parameters, count saved files, not rows of `codes.csv`, which merge copies of a code.
  Random sampling does not choose every pair of subsets with equal probability.
