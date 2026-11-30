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
   * - `qldpc.codes`
     - Classical, quantum, CSS, and subsystem codes; built-in families; distances; code-capacity logical error rates.
   * - `qldpc.decoders`
     - Decoder specifications, error and observable decoders, and Sinter and windowed decoding.
   * - `qldpc.circuits`
     - Stim circuits: memory experiments, noise models, encoders, fault-tolerance certificates, and transversal gates.
   * - `qldpc.abstract`, `qldpc.objects`, and `qldpc.math`
     - Groups, rings, and arrays over them; Pauli labels and Cayley and chain complexes; symplectic and finite-field helpers.
   * - `qldpc.external` and `qldpc.cache`
     - Integrations with external tools, and persistent disk caching.
   * - `qldpc.experimental`
     - Unstable research code, which can change without notice.

Groups, rings, and complexes are inputs to code constructions.
Code methods build and call decoders for code-capacity estimates and distance bounds.
Circuit constructors turn supported qubit codes into Stim circuits, whose detector error models go to decoders directly or through Sinter.

Where to read more
------------------

* **Families:** the docstring of each family in `qldpc.codes`, and `qldpc.abstract` for the rings of lifted products.
* **Distances:** the distance methods of each code class, `qldpc.codes.distance`, and `Exact-search performance and tuning <exact_search_tuning.rst>`__.
* **Logical error rates:** the `decoder guide <decoders/index.rst>`__ and the `code-capacity <examples/logical_error_rates/1_code_capacity.ipynb>`__ and `quantum-memory <examples/logical_error_rates/2_quantum_memory_x_or_z.ipynb>`__ notebooks.
* **Fault tolerance:** `qldpc.circuits.certify_bounded_fault_propagation`, `qldpc.circuits.get_fault_distance`, and the `fault-tolerance certificates notebook <examples/logical_error_rates/5_fault_tolerance_certificates.ipynb>`__.
* **Fields other than GF(2):** `qldpc.circuits` for circuits, and the `decoder guide <decoders/index.rst>`__ for decoders.
* **External tools and caching:** the `installation guide <installation.rst>`__, `qldpc.external.gap`, and `qldpc.cache`.
