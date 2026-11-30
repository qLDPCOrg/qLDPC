# Experiments

This directory holds research scripts that use `qldpc`.
They are not part of the installed `qldpc` package, and the default test and coverage runs do not cover them.
The code-annealing experiment has offline tests that you can run locally, but they do not run in CI.

| Directory | What it does |
| --- | --- |
| [`bivariate_bicycle/`](bivariate_bicycle/README.md) | Brute-force search for bivariate bicycle codes with toric layouts |
| [`quantum_tanner/`](quantum_tanner/README.md) | Search for quantum Tanner codes, by enumeration where cheap and random sampling otherwise |
| [`code_annealing/`](code_annealing/README.md) | Implements and reproduces the code search of [Quantum codes from classical annealing](https://arxiv.org/abs/2607.19574): annealing of CSS and SWEL codes, scored exactly |
| [`distance_tuning/`](distance_tuning/README.md) | Timings of the exact distance searches, and checks of the heuristics behind their tuning |
| [`lattice_surgery/`](lattice_surgery/README.md) | Logical error rates of lattice-surgery gadgets versus quantum memory (experimental; see its warning) |

Run a script with `--help` to see its options.

## Results

Every experiment that saves results stores them in a `results/` directory beside its scripts, which Git ignores.
Its scripts accept `--results-dir` to use another directory instead, such as a scratch directory for a quick trial run; pass the same `--results-dir` to all scripts of an experiment.
The [code standard](../docs/source/contributing/standards/code.rst) says which data files an experiment may commit.
To ignore a data directory that is a symlink, name it in `.gitignore` without a trailing slash, as the root `.gitignore` does for `results`.
Each experiment in the table below holds a CSV summary in its results directory, together with the resumable intermediate data from which that summary is built:

| Experiment | Intermediate data | CSV summary |
| --- | --- | --- |
| Bivariate bicycle | `results/cache/`: disk cache of code parameters | `results/codes.csv`: codes with `k d^2 / n > 1` |
| Quantum Tanner | `results/codes/`: one JSON file per saved code; `results/exact_distances.csv`: exact distances | `results/codes.csv`: parameters of every distinct saved code with `k > 0` |
| Distance tuning | `results/trials.jsonl`: one line per trial of a comparison; `results/constants/`: the measurements of `constants.py` | `results/summary-<tag>.csv`: times of both arms of a comparison on each workload, and their ratios |
| Lattice surgery | `results/{preset}_{run_id}_progress.csv`: Sinter progress | `results/{preset}.csv`: sample counts, from which logical error rates follow |

[The code-annealing guide](code_annealing/README.md#sec-outputs) lists its results.
