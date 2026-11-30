# Bivariate bicycle codes with toric layouts

This experiment searches by brute force for bivariate bicycle codes ([arXiv:2308.07915](https://arxiv.org/abs/2308.07915)) with toric layouts, and keeps those with `k d^2 / n > 1`.
[`run_search.py`](run_search.py) says which codes it covers.

Run these commands from the root of the repository.
A trial run in a scratch directory:

```bash
RESULTS=$(mktemp -d)
python experiments/bivariate_bicycle/run_search.py 6 --num-trials 10 --results-dir "$RESULTS"
python experiments/bivariate_bicycle/collect_results.py --num-trials 10 --results-dir "$RESULTS"
```

A full search for tori of width 12, whose cost grows rapidly with the width:

```bash
python experiments/bivariate_bicycle/run_search.py 12 --workers 8
python experiments/bivariate_bicycle/collect_results.py
```

`collect_results.py` writes the codes to `results/codes.csv`.
Their distances are upper bounds from unseeded random trials, so they can differ between runs.
`collect_results.py` exports only results computed with its own `--num-trials`, so pass the same value to both scripts.
