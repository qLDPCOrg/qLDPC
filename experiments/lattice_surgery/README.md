# Lattice-surgery logical error rates

[`collect_ler.py`](collect_ler.py) samples the logical error rates of lattice-surgery experiments and of quantum memory baselines, whose constructions and sources the [lattice-surgery notebook](../../examples/experimental/lattice_surgery.ipynb) describes.
Its docstring describes its presets and output.

> [!WARNING]
> Lattice surgery in `qldpc.experimental.surgery` is unstable and still pending careful expert review.
> Validate results independently, and pin the `qldpc` version if you depend on them.

Run these commands from the root of the repository.
A trial run in a scratch directory:

```bash
RESULTS=$(mktemp -d)
python experiments/lattice_surgery/collect_ler.py --preset steane-joint --p-values 0.002 \
    --max-shots 1000 --max-errors 10 --workers 2 --results-dir "$RESULTS"
```

Full runs, of which `bb18` can take days:

```bash
python experiments/lattice_surgery/collect_ler.py --preset bb72 --max-shots 1000000 --max-errors 100 --workers 8
python experiments/lattice_surgery/collect_ler.py --preset bb18 --max-shots 10000 --max-errors 100 --workers 8
python experiments/lattice_surgery/collect_ler.py --preset steane-joint --max-shots 1000000 --max-errors 200 --workers 8
```

By default, each run writes sample counts to `experiments/lattice_surgery/results/{preset}.csv`, with a progress file beside it from which a rerun resumes.
A change to tracked files of the repository, even uncommitted, restarts every task, so finish a run before making one.

The logical error rate of a row is `errors / (shots - discards)`.
For `bb18`, surgery uses 15 rounds and memory 9; the CSV gives whole-circuit failure probabilities, so don't compare them as if they covered the same number of rounds.
