Library map
===========

This page shows what each package of qLDPC does, how the packages connect, and where to read about topics that span packages.

Packages
--------

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Package
     - What it does
   * - `qldpc.codes <../../src/qldpc/codes>`__
     - Classical and quantum code classes, including CSS and subsystem codes; built-in code families; code distances and code-capacity logical error rates.
   * - `qldpc.decoders <../../src/qldpc/decoders>`__
     - Built-in decoders and decoders from other packages, for parity-check matrices and Stim detector error models; Sinter adapters and windowed decoders.
   * - `qldpc.circuits <../../src/qldpc/circuits>`__
     - Stim circuits for encoding and memory experiments; noise models; fault-tolerance analysis; transversal gates.
   * - `qldpc.abstract <../../src/qldpc/abstract>`__
     - Groups and finite rings, with arrays and linear algebra over rings.
   * - `qldpc.objects <../../src/qldpc/objects>`__
     - Pauli operators, Tanner graphs, and Cayley and chain complexes.
   * - `qldpc.math <../../src/qldpc/math.py>`__
     - Pauli operators as [X|Z] vectors, and linear algebra over finite fields.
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

Where to read more
------------------

* **Families:** the docstring of each family in `qldpc.codes <../../src/qldpc/codes>`__, and `qldpc.abstract <../../src/qldpc/abstract>`__ for the groups and rings of lifted-product codes.
* **Distances:** the distance methods of each code class, and `qldpc.codes.distance <../../src/qldpc/codes/distance/__init__.py>`__.
* **Logical error rates:** the `decoder guide <decoders/index.rst>`__ and the `code-capacity <examples/logical_error_rates/1_code_capacity.ipynb>`__ and `quantum-memory <examples/logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ notebooks.
* **Fault tolerance:** `qldpc.circuits.certify_bounded_fault_propagation`, `qldpc.circuits.get_fault_distance`, and the `fault-tolerance certificates notebook <examples/logical_error_rates/5_fault_tolerance_certificates.ipynb>`__.
* **External tools and caching:** the `installation guide <installation.rst>`__, `qldpc.external.gap <../../src/qldpc/external/gap.py>`__, and `qldpc.cache <../../src/qldpc/cache.py>`__.
