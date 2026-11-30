# Bivariate bicycle codes with toric layouts

This experiment performs a brute-force search for bivariate bicycle codes of [arXiv:2308.07915](https://arxiv.org/abs/2308.07915) with toric layouts.
In a toric layout, qubits and checks sit on a periodic two-dimensional lattice, and four of the six data qubits addressed by each check are its neighbors on that lattice, as in the toric code; the remaining two connections may be nonlocal.
A bivariate bicycle code has a manifestly toric layout if its generating polynomials have the form `A = 1 + x + ...` and `B = 1 + y + ...`, where `x` and `y` generate cyclic groups whose orders are the width and height of the torus.
The search therefore covers codes with generating polynomials `A = 1 + x + x^ax y^ay` and `B = 1 + y + x^bx y^by`.
Every bivariate bicycle code with a toric layout and three terms per polynomial is equivalent to a code of this form; see `BBCode.get_equivalent_toric_layout_code_data` and the [bivariate bicycle notebook](../../examples/bivariate_bicycle_codes.ipynb).
The [experiments index](../README.md) says which backends bound the distances, and where results go.
Run the commands below from the root of the repository.

1. `run_search.py DIM_X` searches over every torus with width `DIM_X` and height between `--min-order` and `DIM_X`, skipping codes that are equivalent by symmetry or whose generating polynomials reduce to monomials.
   It saves code parameters `(n, k, d)` to the disk cache `results/cache/`, and resumes from that cache if interrupted.
   To save time, codes with an encoding rate `k / n` below `--min-rate` are saved as `(n, k, None)`, without computing their distance.
2. `collect_results.py` exports every cached code with `r = k d^2 / n > 1` to `results/codes.csv`, with one row `Rx, Ry, ax, ay, bx, by, n, k, d, r` per code, where `Rx` and `Ry` are the orders of `x` and `y`.

```bash
python experiments/bivariate_bicycle/run_search.py 12 --workers 8
python experiments/bivariate_bicycle/collect_results.py
```

Code distances are upper bounds, each minimized over `--num-trials` randomized trials.
Before symmetry reduction, each torus height contributes roughly `DIM_X^4` candidate codes, so the cost of a search grows rapidly with `DIM_X`.
`collect_results.py` only exports results computed with its own `--num-trials`, so pass the same value to both scripts.
To try the pipeline cheaply first, write a small search to a new private scratch directory:

```bash
RESULTS=$(mktemp -d)
python experiments/bivariate_bicycle/run_search.py 6 --num-trials 10 --results-dir "$RESULTS"
python experiments/bivariate_bicycle/collect_results.py --num-trials 10 --results-dir "$RESULTS"
```
