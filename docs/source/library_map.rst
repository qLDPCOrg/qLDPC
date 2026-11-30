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
     - Stim circuits for encoding and memory experiments; noise models; fault-tolerance analysis; transversal gates.
   * - `qldpc.abstract <../../src/qldpc/abstract>`__
     - Groups and finite rings, with arrays and linear algebra over rings.
   * - `qldpc.objects <../../src/qldpc/objects>`__
     - Pauli operators, Tanner graphs, and Cayley and chain complexes.
   * - `qldpc.math <../../src/qldpc/math.py>`__
     - Pauli strings as vectors of their X and Z parts, and linear algebra over finite fields.
   * - `qldpc.external <../../src/qldpc/external>`__
     - Interfaces to GAP and the ``sqetch`` distance estimator.
   * - `qldpc.cache <../../src/qldpc/cache.py>`__
     - Caching of function results on disk.
   * - `qldpc.experimental <../../src/qldpc/experimental>`__
     - Research code for lattice surgery, bases of logical operators, and benchmarks of state preparation; its API can change without notice.

Some code constructors take groups and rings from `qldpc.abstract <../../src/qldpc/abstract>`__, and some build complexes from `qldpc.objects <../../src/qldpc/objects>`__.
Code-capacity estimates and some distance bounds use decoders from `qldpc.decoders <../../src/qldpc/decoders>`__.
Circuit builders in `qldpc.circuits <../../src/qldpc/circuits>`__ make Stim circuits from qubit codes.
`qldpc.decoders <../../src/qldpc/decoders>`__ decodes the detector error models of these circuits, directly or through Sinter.
The `decoder guide <decoders/index.rst>`__ explains how to choose and use decoders, and the `logical-error-rate examples <examples/index.rst#examples-logical-error-rates>`__ show code-capacity and circuit-level workflows.
