Library map
===========

This page shows what each package of qLDPC does, how the packages connect, and where to read more.

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Package
     - What it does
   * - `qldpc.codes <../../src/qldpc/codes>`__
     - Classical and quantum code classes; built-in code families; code distances and code-capacity logical error rates.
   * - `qldpc.decoders <../../src/qldpc/decoders>`__
     - Decoders for parity-check matrices and Stim detector error models, including adapters for Sinter.
   * - `qldpc.circuits <../../src/qldpc/circuits>`__
     - Stim circuits for encoding, memory experiments, and state-preparation diagnostics; noise models; sampled logical error and discard rates; fault-tolerance analysis; transversal gates.
   * - `qldpc.abstract <../../src/qldpc/abstract>`__
     - Groups and finite rings, with arrays and linear algebra over rings.
   * - `qldpc.objects <../../src/qldpc/objects>`__
     - Single-qudit Pauli operators, Tanner graphs, and Cayley and chain complexes.
   * - `qldpc.math <../../src/qldpc/math.py>`__
     - Pauli strings as vectors of their X and Z parts, and linear algebra over finite fields.
   * - `qldpc.external <../../src/qldpc/external>`__
     - Interfaces to GAP, the ``sqetch`` distance estimator, and online sources of codes and groups.
   * - `qldpc.cache <../../src/qldpc/cache.py>`__
     - Caching of function results on disk.
   * - `qldpc.experimental <../../src/qldpc/experimental>`__
     - Research code for lattice surgery, bases of logical operators, and benchmarks of state preparation.
       For Clifford+T circuits, it also provides tools to trace how errors propagate and to certify bounded fault propagation.
       The experimental API can change without notice.

Some code constructors take groups and rings from `qldpc.abstract <../../src/qldpc/abstract>`__, and some build complexes from `qldpc.objects <../../src/qldpc/objects>`__.
Code-capacity estimates and some distance bounds use decoders from `qldpc.decoders <../../src/qldpc/decoders>`__.
Circuit builders in `qldpc.circuits <../../src/qldpc/circuits>`__ make Stim circuits from binary codes.
`qldpc.decoders <../../src/qldpc/decoders>`__ decodes the detector error models of these circuits, directly or through Sinter.
For example, this estimates the logical error rate of a memory experiment with Sinter:

.. code-block:: python

   import sinter

   from qldpc import circuits, codes, decoders
   from qldpc.objects import Pauli

   code = codes.SurfaceCode(3)
   noise_model = circuits.DepolarizingNoiseModel(1e-3)
   circuit = circuits.get_memory_experiment(
       code, basis=Pauli.Z, num_rounds=3, noise_model=noise_model
   )
   sinter_decoder = decoders.SinterDecoder(decoder=decoders.mwpm())
   (stats,) = sinter.collect(
       tasks=[sinter.Task(circuit=circuit, decoder="mwpm")],
       custom_decoders={"mwpm": sinter_decoder},
       num_workers=1,
       max_shots=1000,
   )
   logical_error_rate = stats.errors / stats.shots

In a script, run this under ``if __name__ == "__main__":``, since Sinter starts worker processes.

Constructors that look up named or published data, such as `qldpc.codes.ClassicalCode.from_name`, `qldpc.codes.QuditCode.from_qecdb_id`, and `qldpc.abstract.Group.from_name`, get it through `qldpc.external <../../src/qldpc/external>`__, which may run GAP or download the data.
Permutation automorphism groups of classical codes, which transversal-gate searches use, also come through `qldpc.external <../../src/qldpc/external>`__.
Some distance bounds run GAP or ``sqetch`` through it.
`qldpc.cache <../../src/qldpc/cache.py>`__ keeps the results of these lookups, and of some other slow computations, on disk.

To read more:

* `qLDPC basics <examples/basics.ipynb>`__ builds classical, CSS, and subsystem codes from matrices.
* For how many threads exact searches use, see ``help(qldpc)`` (the reference of `qldpc`); for which method to try when a search is slow, see `qldpc.codes.distance.DistanceMethod`.
* The `decoder guide <decoders/index.rst>`__ explains how to choose and use decoders.
* The `logical-error-rate examples <examples/index.rst#examples-logical-error-rates>`__ show code-capacity and circuit-level workflows.
* The other `examples <examples/index.rst>`__ cover noise models, transversal gates, lattice surgery, and more.
* The `qldpc` API reference documents each class and function, with its conventions, limitations, and literature.

Future changes
--------------

In a future release, qLDPC will switch BP+OSD and BP+LSD to `ldpc 3 <https://github.com/qec-codes/ldpc/blob/v3.0.0/docs/from_v2.md>`__.
This affects calls that select BP+OSD implicitly, including binary decoding with no decoder specified.
Record both package versions and the decoder settings to reproduce an experiment.
Even with explicit settings, the new implementations can choose different corrections.
For example, higher-order LSD will weight faults by their probabilities rather than just counting them.

Keep the current option names until the upgrade.
The new defaults will be 30 iterations of minimum-sum BP, serial updates by check, and single precision.
Repair will use each fault's minimum log-likelihood ratio across iterations rather than its final value.

After the upgrade:

* Replace ``max_iter`` with ``max_iterations``.
  To retain the current default of one iteration per column at most, pass the column count explicitly.
  Zero will skip BP.
* Replace ``bp_method`` with ``check_update``.
  Use ``check_update="ProductSum", schedule="SingleScanFlooding"`` for the current default rule and schedule.
  For a fixed serial order, use ``schedule="SerialVerticalBitwise", layers=[[i] for i in order]``.
* Replace ``ms_scaling_factor`` with ``min_sum_normalization`` for values in (0, 1].
  Replace ``omp_thread_count`` with ``num_threads`` in qLDPC specifications.
  Native ldpc 3 decoders take ``num_threads`` at decode time, not at construction.
  Adaptive scaling, repeated random shuffling, forced higher-order LSD, and belief-find decoding have no direct replacement.
* Use ``decode_errors`` rather than relying on the decoder being a native subclass.
