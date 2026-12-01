# Quantum codes from classical annealing

This experiment implements and reproduces the code search of [Quantum codes from classical annealing](https://arxiv.org/abs/2607.19574) (arXiv:2607.19574); [CITATION.md](CITATION.md) says how to cite it.
At a fixed number of physical and logical qubits, it searches CSS codes, or self-dual CSS codes with equivalent logicals (SWEL codes), by simulated annealing over local Clifford conjugations, and scores each proposed code exactly by its distance and its number of minimum-weight logical operators.
[`paper_data/`](paper_data/) holds the paper's codes, and [`core/run_annealing.py`](core/run_annealing.py) runs one search.

Run these commands from the root of a clone of qLDPC, in an environment with this clone's qLDPC and matplotlib, such as one set up by `python -m pip install . matplotlib`.
Each script runs as a module, such as `python -m experiments.code_annealing.write_jobs`, explains its options with `--help`, and writes under `experiments/code_annealing/results/` unless given `--results-dir`.
[ENVIRONMENT.md](ENVIRONMENT.md) gives the requirements, and how to run on a server.

<a name="sec-rebuild-figures"></a>
## Check and rebuild the paper's results

```bash
python -m experiments.code_annealing.check_claims
python -m experiments.code_annealing.reproduce_paper --skip-figures
```

`check_claims` recounts every code of `paper_data/` exactly, and prints the evidence for the paper's headline claims, in seconds.
`reproduce_paper --skip-figures` writes the paper's table and appendix listings to `results/paper/data/`, in about five minutes.
Without `--skip-figures`, it also simulates every code and saves the paper's figures to `results/paper/figures/`, which takes many hours on one core.
It also saves `error_rates.pdf` there, which is not in the paper.
Small `--max-qubits` and `--num-samples` give a quick look.
To simulate in parallel instead, run `make_figures` after `reproduce_paper --skip-figures`:

```bash
python -m experiments.code_annealing.make_figures --results-dir experiments/code_annealing/results/paper --workers 8
```

[REPRODUCTION.md](REPRODUCTION.md) maps each table and figure of the paper to its command.

<a name="sec-rerun-searches"></a>
## Rerun the searches

A trial campaign of a few short searches, in `results/test/`:

```bash
python -m experiments.code_annealing.write_jobs --test
parallel -j 4 < experiments/code_annealing/results/test/logs/jobs.txt
python -m experiments.code_annealing.progress_report --test
python -m experiments.code_annealing.collect_data --test
python -m experiments.code_annealing.make_figures --test
```

Without [GNU parallel](https://www.gnu.org/software/parallel/), `bash experiments/code_annealing/results/test/logs/jobs.txt` runs the jobs one at a time.
The paper's campaign, which `write_jobs` writes without `--test`, is 5700 searches and takes about 10^4 core-hours.
`--qubits`, `--code-types`, and `--max-seeds` select part of it, and `--epochs` shortens every search, as in this campaign of the smallest codes:

```bash
python -m experiments.code_annealing.write_jobs --qubits 20 22 24 --max-seeds 4 --epochs 100
parallel -j 4 < experiments/code_annealing/results/logs/jobs.txt
python -m experiments.code_annealing.collect_data --scrape
python -m experiments.code_annealing.make_figures
```

`collect_data` keeps the best code of each size (the greatest distance, and then the fewest minimum-weight logical operators), and writes the LaTeX tables and listings only if it has a scrape of [qecdb.org](https://qecdb.org) that matches its codes; `--scrape` takes a new one, which needs network access.

## How the code implements the paper

Each part of the paper's method has one home in the code:

| In the paper | In the experiment |
| --- | --- |
| The CSS and SWEL searches, and the gates that they propose | `core/proposals.py` |
| The energy function | `energy()` in `core/annealing.py` |
| Adaptive annealing | `core/annealing.py` |
| Warm starts from the best of many random self-dual codes | `--init-samples` and `--self-dual-start` of `core/run_annealing.py` |
| The campaign: code sizes, epochs, seeds, and starting codes | `CAMPAIGN`, `NUM_SEEDS`, and `INIT_SAMPLES` in `write_jobs.py` |
| Reducing stabilizer weights | `reduce_weights()` in `core/code_files.py` |
| The Gilbert-Varshamov bounds | `analysis/gv_bounds.py` |
| The table of best codes | `analysis/latex_tables.py` |
| The comparison with qecdb.org | `analysis/scrape_qecdb.py` |
| The logical error rates of a lookup decoder with discards | `figures/common.py` |
| The estimates of logical error rates from counts of minimum-weight logical operators | `analysis/half_supports.py` and `figures/plot_error_estimates.py` |

<a name="sec-outputs"></a>
## Outputs

Under the results directory, `logs/` holds the jobs file and each search's checkpoint, records of its best codes, and log; `data/` the best codes, scrapes, and tables; `figures/` the PDF figures; and `cache/` the simulations that the figures reuse.
`--test` and `reproduce_paper` use the same layout in subdirectories `test/` and `paper/` of the results directory.
`jobs.txt` holds shell commands and `cache/` pickled simulations, so use only results directories that you trust.

## Pitfalls

- A search repeats exactly only with the same software on the same kind of machine, so a rerun can find codes other than the paper's.
- qecdb.org changes, so a table made from a new scrape can differ from the paper's in its comparison with qecdb.org.
- To resume after an interruption, or to extend a campaign, run `write_jobs` again and then its jobs.
  Change only `--qubits`, `--code-types`, or `--max-seeds`: unfinished searches resume with their old settings, so other changes would mix settings within a campaign.
- `collect_data` keeps the best codes already in `data/`, and reads every search in `logs/` whatever its `--tag`, so run each campaign with other settings, such as the campaign of the smallest codes above and the paper's campaign, in a results directory of its own (`--results-dir`).
- Run all the jobs of a results directory on one machine, since a search's lock does not stop a process on another machine from running it too.
- The cache does not record the version of qLDPC or of the simulations, so delete `cache/` after updating qLDPC or changing `figures/`.
