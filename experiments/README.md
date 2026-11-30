# Experiments

Research scripts that use `qldpc`, which are not part of the installed package.

| Directory | What it does |
| --- | --- |
| [`bivariate_bicycle/`](bivariate_bicycle/README.md) | Searches for bivariate bicycle codes with toric layouts |
| [`quantum_tanner/`](quantum_tanner/README.md) | Searches for small quantum Tanner codes |
| [`code_annealing/`](code_annealing/README.md) | Reproduces the code search of [Quantum codes from classical annealing](https://arxiv.org/abs/2607.19574) |
| [`distance_tuning/`](distance_tuning/README.md) | Times the exact distance searches, and checks their tuning |
| [`lattice_surgery/`](lattice_surgery/README.md) | Samples logical error rates of lattice surgery (experimental) |

By default, each experiment writes its results to a Git-ignored `results/` directory at its root; where scripts accept `--results-dir`, pass the same value to each stage.
