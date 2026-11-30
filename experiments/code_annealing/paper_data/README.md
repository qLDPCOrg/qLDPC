# Data of the paper

These files hold the codes of [the paper](https://arxiv.org/abs/2607.19574), and the data that its table and claims compare them with.
No script writes them; [`check_claims`](../check_claims.py) and [`reproduce_paper`](../reproduce_paper.py) read them.

- `annealed_codes.txt` and `annealed_codes_swel.txt`: the best CSS and SWEL code of each size that the paper's campaign found, with minimum-weight stabilizer generators, in the format of [`core/code_files.py`](../core/code_files.py).
- `searches.txt`: the search that found each code, by the name under which `write_jobs` writes its command.
- `scrape_qecdb_2026-11-14.txt`: the best known neighbors of each code at [qecdb.org](https://qecdb.org) on that date, in the format of [`analysis/scrape_qecdb.py`](../analysis/scrape_qecdb.py).
  It takes the database's parameters as listed, without recomputing them.
- `automorphisms_swel_n20_k06.txt`: Stim circuits that generate SWAP-transversal logical Clifford gates of the [[20, 6, 4]] SWEL code.

To load a code, from the root of the repository:

```python
from experiments.code_annealing.core.code_files import read_code_file, recount

entries = read_code_file("experiments/code_annealing/paper_data/annealed_codes_swel.txt")
code = entries[0].code  # a qldpc.codes.CSSCode
recount(entries[0])  # recounts the distance and minimum-weight logical operators, or raises
swel = code.to_swel()  # with logical operators whose X and Z parts are equal
```
